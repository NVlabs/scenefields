# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare collision-checked robot/object states in the cuRobo environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from scenefields.data import atomic_json
from scenefields.robot import RobotConfigurationRejected, RobotGeometry
from scenefields.scene import file_state, load_config, pose_matrix, resolve_path, validate_scene

from . import PREPARATION_FORMAT
from .assets import appearance_files, asset_files, asset_mesh, prepare_assets
from .collision import CollisionMesh
from .placement import PlacementRejected, place_objects
from .urdf import complete_joints, prepare_urdf


def pose7(transform):
    from scipy.spatial.transform import Rotation

    quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return [*transform[:3, 3].tolist(), float(quaternion[3]), *quaternion[:3].tolist()]


def collision_world(config, objects):
    base_inverse = np.linalg.inv(pose_matrix(config["robot"].get("base_pose", {})))
    environment = config["environment"]
    table = environment["table"]
    world = {
        "cuboid": {
            "table": {
                "dims": table["size_m"],
                "pose": pose7(base_inverse @ pose_matrix(table.get("pose", {}))),
            }
        },
        "mesh": {},
    }
    for fixed in environment.get("fixed", []):
        transform = base_inverse @ pose_matrix(fixed.get("pose", {}))
        if "primitive" in fixed:
            world["cuboid"][fixed["id"]] = {
                "dims": fixed["primitive"]["box_m"],
                "pose": pose7(transform),
            }
        else:
            world["mesh"][fixed["id"]] = {
                "file_path": str(resolve_path(config, fixed["mesh"])),
                "pose": pose7(transform),
            }
    grasp = config.get("interaction", {}).get("mode", "tabletop_clutter") != "tabletop_clutter"
    for index, record in enumerate(objects):
        if index == 0 and grasp:
            continue  # Intended contact is checked against exact target geometry.
        mesh = asset_mesh(record, record["scale"])
        world["mesh"][f"object_{index}"] = {
            "vertices": mesh.vertices.tolist(),
            "faces": mesh.faces.tolist(),
            "pose": pose7(base_inverse @ np.asarray(record["T_world_from_object"])),
        }
    return world


def validate_target(config, objects):
    import trimesh

    if not objects:
        return
    env = config["environment"]
    table = env["table"]
    obstacles = [(trimesh.creation.box(table["size_m"]), pose_matrix(table.get("pose", {})))]
    for fixed in env.get("fixed", []):
        mesh = (
            trimesh.creation.box(fixed["primitive"]["box_m"])
            if "primitive" in fixed
            else trimesh.load(resolve_path(config, fixed["mesh"]), force="mesh")
        )
        obstacles.append((mesh, pose_matrix(fixed.get("pose", {}))))
    for record in objects[1:]:
        obstacles.append(
            (
                asset_mesh(record, record["scale"]),
                np.asarray(record["T_world_from_object"]),
            )
        )
    manager = trimesh.collision.CollisionManager()
    for index, (mesh, transform) in enumerate(obstacles):
        manager.add_object(str(index), mesh, transform=transform)
    target = objects[0]
    mesh = asset_mesh(target, target["scale"])
    transform = np.asarray(target["T_world_from_object"])
    solid = CollisionMesh(mesh)
    if manager.in_collision_single(mesh, transform=transform) or any(
        solid.contains_overlap(CollisionMesh(other), transform, other_transform)
        for other, other_transform in obstacles
    ):
        raise PlacementRejected("Grasp target intersects environment or clutter")


def prepare(config_path, cache):
    config = validate_scene(load_config(config_path))
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    assets = prepare_assets(config, cache / "objects")
    if not config.get("robot"):
        return _prepare_robot_free(config, cache, assets)
    urdf, joint_metadata, robot_files = prepare_urdf(config, cache / "robot")
    base = pose_matrix(config["robot"].get("base_pose", {}))
    geometry = RobotGeometry(
        resolve_path(config, config["robot"]["curobo_robot_config"]),
        urdf=urdf,
        scene=collision_world(config, []),
        tool_link=config["robot"].get("end_effector_link"),
        max_batch_size=128,
        seed=int(config.get("seed", 42)),
    )
    from .grasps import prepare_interaction

    sphere_cache = {}
    grasp = None
    contact = None
    if config.get("interaction", {}).get("mode", "tabletop_clutter") != "tabletop_clutter":
        from .contact import GripperContact
        from .grasps import GraspGenerator

        grasp = GraspGenerator(config)
        contact = GripperContact(urdf, config["interaction"]["contact"])
    temporary = cache / "poses.jsonl.partial"
    with temporary.open("w") as stream, (cache / "pose_rejections.jsonl").open("w") as rejected:
        for scene_id in range(int(config["num_scenes"])):
            for attempt in range(
                int(config.get("acceptance", {}).get("maximum_attempts_per_scene", 100))
            ):
                rng = np.random.default_rng(
                    np.random.SeedSequence([int(config.get("seed", 42)), scene_id, attempt])
                )
                try:
                    objects = place_objects(config, assets, rng)
                    geometry.update_world(collision_world(config, objects))
                    q, interaction = prepare_interaction(
                        config, objects, geometry, grasp, rng, scene_id, contact
                    )
                    if interaction:
                        validate_target(config, objects)
                    spheres = (
                        geometry.forward(q).get_link_spheres().detach().cpu().numpy().reshape(-1, 4)
                    )
                    spheres[:, :3] = spheres[:, :3] @ base[:3, :3].T + base[:3, 3]
                    joints = complete_joints(geometry.full_joints(q), joint_metadata)
                    record = {
                        "scene_id": scene_id,
                        "pose_attempt": attempt,
                        "joints": joints,
                        "objects": objects,
                        "interaction": interaction,
                        "robot_spheres_world": spheres.tolist(),
                    }
                    if config["robot"].get("conditional_held_object_prompts", False):
                        from .spheres import prepare_held_object_spheres

                        prepare_held_object_spheres(
                            record,
                            count=config["robot"].get("held_object_sphere_count", 32),
                            cache=sphere_cache,
                        )
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    print(
                        json.dumps(
                            {
                                "phase": "poses",
                                "completed": scene_id + 1,
                                "expected": config["num_scenes"],
                            }
                        ),
                        flush=True,
                    )
                    break
                except (PlacementRejected, RobotConfigurationRejected) as exc:
                    rejected.write(
                        json.dumps({"scene_id": scene_id, "attempt": attempt, "reason": str(exc)})
                        + "\n"
                    )
            else:
                raise RuntimeError(f"Scene {scene_id}: pose rejection limit exceeded")
    temporary.replace(cache / "poses.jsonl")
    files = {
        **robot_files,
        str(resolve_path(config, config["robot"]["curobo_robot_config"])): file_state(
            resolve_path(config, config["robot"]["curobo_robot_config"])
        ),
    }
    for record in assets:
        files.update(record["source_files"])
    files.update(appearance_files(config))
    for fixed in config["environment"].get("fixed", []):
        if "mesh" in fixed:
            files.update(asset_files(resolve_path(config, fixed["mesh"])))
    robot_config_path = resolve_path(config, config["robot"]["curobo_robot_config"])
    robot_config = yaml.safe_load(robot_config_path.read_text())
    kinematics = robot_config.get("robot_cfg", robot_config).get("kinematics", {})
    if isinstance(kinematics.get("collision_spheres"), str):
        sphere_path = (robot_config_path.parent / kinematics["collision_spheres"]).resolve()
        files[str(sphere_path)] = file_state(sphere_path)
    if grasp is not None:
        files.update(grasp.provenance.get("source_files", {}))
    atomic_json(
        cache / "preparation.json",
        {
            "format": PREPARATION_FORMAT,
            "config_text": config["_config_text"],
            "source_files": files,
            "urdf": str(urdf),
            "pose_catalog": file_state(cache / "poses.jsonl"),
        },
    )
    return cache / "poses.jsonl"


def _prepare_robot_free(config, cache, assets):
    """Prepare the same collision-checked clutter without robot dependencies."""
    temporary = cache / "poses.jsonl.partial"
    with temporary.open("w") as stream, (cache / "pose_rejections.jsonl").open("w") as rejected:
        for scene_id in range(int(config["num_scenes"])):
            for attempt in range(
                int(config.get("acceptance", {}).get("maximum_attempts_per_scene", 100))
            ):
                rng = np.random.default_rng(
                    np.random.SeedSequence([int(config.get("seed", 42)), scene_id, attempt])
                )
                try:
                    objects = place_objects(config, assets, rng)
                except PlacementRejected as exc:
                    rejected.write(
                        json.dumps({"scene_id": scene_id, "attempt": attempt, "reason": str(exc)})
                        + "\n"
                    )
                    continue
                stream.write(
                    json.dumps(
                        {
                            "scene_id": scene_id,
                            "pose_attempt": attempt,
                            "objects": objects,
                            "joints": {},
                            "interaction": None,
                            "robot_spheres_world": [],
                        }
                    )
                    + "\n"
                )
                stream.flush()
                print(
                    json.dumps(
                        {
                            "phase": "poses",
                            "completed": scene_id + 1,
                            "expected": config["num_scenes"],
                        }
                    ),
                    flush=True,
                )
                break
            else:
                raise RuntimeError(f"Scene {scene_id}: pose rejection limit exceeded")
    temporary.replace(cache / "poses.jsonl")
    files = {}
    for record in assets:
        files.update(record["source_files"])
    files.update(appearance_files(config))
    for fixed in config["environment"].get("fixed", []):
        if "mesh" in fixed:
            files.update(asset_files(resolve_path(config, fixed["mesh"])))
    atomic_json(
        cache / "preparation.json",
        {
            "format": PREPARATION_FORMAT,
            "config_text": config["_config_text"],
            "source_files": files,
            "urdf": None,
            "pose_catalog": file_state(cache / "poses.jsonl"),
        },
    )
    return cache / "poses.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache", required=True)
    arguments = parser.parse_args()
    prepare(arguments.config, arguments.cache)
