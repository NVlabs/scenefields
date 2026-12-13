# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GraspGenX candidates and cuRobo IK/FK for tabletop grasp scenes."""

from __future__ import annotations

import numpy as np

from scenefields.scene import file_state, pose_matrix, resolve_path

from .assets import asset_mesh
from .placement import PlacementRejected


class GraspGenerator:
    def __init__(self, config, *, worker=False):
        import sys

        self.config = config
        self.python = None if worker else config.get("environments", {}).get("grasp_python")
        self.provenance = {}
        if self.python and str(self.python) != sys.executable:
            return
        self.python = None
        import torch
        from graspgenx.fast_inference.cpp_runtime import (
            NativeCppRuntime,
            NativeGripperEmbeddings,
            required_runtime_artifacts,
        )

        settings = config["interaction"]["graspgenx"]
        self.seed = int(config.get("seed", 42))
        embedding_path = resolve_path(config, settings["embeddings"])
        with np.load(embedding_path, allow_pickle=False) as data:
            self.gripper = NativeGripperEmbeddings(
                generator=torch.from_numpy(data["generator_embedding"].reshape(512))
                .cuda()
                .half()
                .contiguous(),
                discriminator=torch.from_numpy(data["discriminator_embedding"].reshape(512))
                .cuda()
                .float()
                .contiguous(),
                depth=float(data["gripper_depth"]),
            )
        self.runtime = NativeCppRuntime(
            artifact_directory=resolve_path(config, settings["artifacts"]),
            library_path=resolve_path(config, settings["library"]),
            denoiser=settings.get("denoiser", "ddpm"),
            diffusion_grasps=int(settings.get("diffusion_grasps", 100)),
            obb_grasps=int(settings.get("obb_grasps", 50)),
            seed=self.seed,
        )
        self.provenance = {
            "embeddings": str(embedding_path),
            "library": str(self.runtime.library_path),
            "source_files": {
                str(path): file_state(path)
                for path in (
                    embedding_path,
                    self.runtime.library_path,
                    *required_runtime_artifacts(
                        self.runtime.artifact_directory,
                        diffusion_grasps=self.runtime.diffusion_grasps,
                        obb_grasps=self.runtime.obb_grasps,
                        denoiser=self.runtime.denoiser,
                    ),
                )
            },
        }

    def infer(self, record, sequence=0):
        if self.python:
            import json
            import os
            import subprocess
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory(prefix="scenefields-grasp-") as temporary:
                root = Path(temporary)
                input_file = root / "object.json"
                output = root / "grasps.npz"
                input_file.write_text(json.dumps(record))
                config_file = root / "config.json"
                config_file.write_text(json.dumps(self.config))
                environment = os.environ.copy()
                environment["PYTHONPATH"] = (
                    str(Path(__file__).resolve().parents[2])
                    + os.pathsep
                    + environment.get("PYTHONPATH", "")
                )
                subprocess.run(
                    [
                        str(self.python),
                        "-m",
                        "scenefields.sdg.grasps",
                        "--config-json",
                        str(config_file),
                        "--object",
                        str(input_file),
                        "--output",
                        str(output),
                        "--sequence",
                        str(sequence),
                    ],
                    env=environment,
                    check=True,
                )
                with np.load(output, allow_pickle=False) as data:
                    self.provenance = json.loads(str(data["provenance"]))
                    return data["grasps"].copy(), data["scores"].copy()
        import torch
        import trimesh

        mesh = asset_mesh(record, record["scale"])
        points, _ = trimesh.sample.sample_surface(mesh, 4096, seed=self.seed + sequence)
        result = self.runtime.infer(
            torch.as_tensor(points, dtype=torch.float32, device="cuda"),
            self.gripper,
            seed=self.seed,
            sequence_offset=sequence * 6000,
        )
        if bool(result.ptv3_topology_overflow.any()):
            raise PlacementRejected("GraspGenX topology overflow")
        return (
            result.grasps.detach().cpu().numpy(),
            result.confidence.detach().cpu().numpy().reshape(-1),
        )


def prepare_interaction(config, objects, geometry, generator, rng, scene_id, contact=None):
    interaction = config.get("interaction", {})
    mode = interaction.get("mode", "tabletop_clutter")
    if mode == "tabletop_clutter":
        return geometry.sample_joints(1)[0], None
    if mode != "tabletop_grasp":
        raise ValueError(f"Unknown interaction mode {mode}")
    if generator is None or not objects:
        raise ValueError("Grasp scenes require GraspGenX and objects")
    if contact is None:
        raise ValueError("Grasp scenes require configured gripper contact geometry")
    if not config["robot"].get("end_effector_link"):
        raise ValueError("Grasp scenes require robot.end_effector_link")
    grasp_to_tool = pose_matrix(interaction["T_grasp_from_tool"])
    target = objects[0]
    candidates, scores = generator.infer(target, scene_id)
    base = pose_matrix(config["robot"].get("base_pose", {}))
    # A rejected candidate's FK residual must not move subsequent IK targets.
    original_robot_object = np.linalg.inv(base) @ np.asarray(target["T_world_from_object"])
    order = np.argsort(scores)[::-1]
    for index in order:
        if not np.isfinite(candidates[index]).all() or not np.isfinite(scores[index]):
            continue
        attachment = candidates[index] @ grasp_to_tool
        goal = original_robot_object @ attachment
        result = geometry.solve(goal[None])
        if not bool(result.success.reshape(-1)[0]):
            continue
        q = (result.js_solution.position.reshape(-1, len(geometry.joint_names))[0]
             .detach().cpu().numpy())
        robot_object = geometry.tool_transform(q)[0] @ np.linalg.inv(attachment)
        from .contact import ContactRejected

        try:
            full, contact_metrics = contact.close(
                geometry.full_joints(q), asset_mesh(target, target["scale"]), robot_object
            )
        except ContactRejected:
            continue
        # Ensure the FK/collision model and renderer use the same gripper state.
        for name, value in full.items():
            if name in geometry.joint_names:
                q[geometry.joint_names.index(name)] = value
            elif abs(value - geometry.full_joints(q).get(name, value)) > 1e-6:
                raise ValueError(
                    "Gripper closure changes a locked cuRobo joint; unlock it in the robot config"
                )
        if not geometry.valid_joints(q)[0]:
            continue
        target["T_world_from_object"] = (base @ robot_object).tolist()
        return q, {
            "mode": mode,
            "target_scene_instance_id": target["scene_instance_id"],
            "grasp_index": int(index),
            "score": float(scores[index]),
            "T_object_from_grasp": candidates[index].tolist(),
            "T_grasp_from_tool": grasp_to_tool.tolist(),
            "provenance": generator.provenance,
            "contact": contact_metrics,
        }
    raise PlacementRejected("No feasible grasp/IK pose")


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run GraspGenX in its qualified environment")
    for name in ("config-json", "object", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    args = parser.parse_args()
    generator = GraspGenerator(json.loads(Path(args.config_json).read_text()), worker=True)
    poses, scores = generator.infer(json.loads(Path(args.object).read_text()), args.sequence)
    np.savez_compressed(
        args.output,
        grasps=poses,
        scores=scores,
        provenance=np.asarray(json.dumps(generator.provenance)),
    )
