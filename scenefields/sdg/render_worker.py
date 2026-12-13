# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated Isaac worker; commit shards before bypassing fragile Kit teardown."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np

from scenefields.data import DatasetWriter
from scenefields.robot import rasterize_spheres
from scenefields.scene import capture_rigs, load_config

from .conditional import (
    add_conditional_prompts,
    half_resolution_mask,
    held_object_mask,
    validate_conditional_prompts,
)
from .isaac import ANNOTATION_FAILURE_EXIT_CODE, UnlabelledGeometryError


def populate_prompts(config, record, view):
    prior_enabled = bool(config.get("robot") and config["robot"].get("sphere_prompts", True))
    view["prompt_available"] = np.array([prior_enabled], bool)
    view["task_supervision_valid"] = np.array(
        [True, True, "rgb_right" in view],
        bool,
    )
    spheres = np.asarray(record["robot_spheres_world"]).reshape(-1, 4).copy()
    transform = np.linalg.inv(view["calibration/T_world_from_left"])
    spheres[:, :3] = spheres[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    view["robot_sphere_mask_left"] = rasterize_spheres(
        spheres,
        view["calibration/K_left"],
        view["depth_left"].shape[1],
        view["depth_left"].shape[0],
    )
    if (config.get("robot") or {}).get("conditional_held_object_prompts", False):
        add_conditional_prompts(record, view)


def rejection_reason(config, record, views):
    acceptance = config.get("acceptance", {})
    conditional = (config.get("robot") or {}).get("conditional_held_object_prompts", False)
    minimum = int(acceptance.get("minimum_visible_objects", 1)) if record["objects"] else 0
    if any(len(view["instances"]) < minimum for view in views.values()):
        return "insufficient visible objects"
    if max(int(v["robot_mask_left"].sum()) for v in views.values()) < int(
        acceptance.get("minimum_robot_pixels_one_view", 0)
    ):
        return "robot out of view"
    if not record.get("interaction"):
        return None
    if any(
        int(held_object_mask(record, v).sum())
        < int(acceptance.get("minimum_held_object_pixels", 1 if conditional else 0))
        for v in views.values()
    ):
        return "held object out of view"
    if conditional:
        for stride, name, reason in (
            (
                1,
                "minimum_added_object_sphere_pixels",
                "object spheres do not distinguish paired priors",
            ),
            (
                2,
                "minimum_added_object_sphere_pixels_half",
                "object sphere distinction lost at network prior resolution",
            ),
        ):

            def at_resolution(mask):
                return half_resolution_mask(mask) if stride == 2 else mask

            if any(
                np.count_nonzero(
                    at_resolution(v["robot_with_held_object_sphere_mask_left"])
                    != at_resolution(v["robot_sphere_mask_left"])
                )
                < int(acceptance.get(name, 1))
                for v in views.values()
            ):
                return reason
    return None


def render(config_path, cache, staging, resume):
    config = load_config(config_path)
    cache = Path(cache)
    staging = Path(staging)
    state = json.loads((cache / "preparation.json").read_text())
    records = [json.loads(line) for line in (cache / "poses.jsonl").read_text().splitlines()]
    manifest = json.loads((staging / "manifest.json").read_text())
    writer = DatasetWriter(
        staging, manifest, shard_size=int(config.get("shard_size", 128)), resume=True
    )
    from .isaac import IsaacRenderer

    # The parent checked preparation file metadata. Reuse each asset's
    # dependency map rather than reparsing every OBJ on startup and every scene.
    mesh_files = {}
    asset_index = cache / "objects" / "assets.json"
    if asset_index.exists():
        for asset in json.loads(asset_index.read_text()):
            files = asset["source_files"]
            if any(state["source_files"].get(path) != value for path, value in files.items()):
                raise ValueError("Prepared mesh dependency metadata disagrees with source provenance")
            mesh_files[asset["source_path"]] = files
    renderer = IsaacRenderer(config, state["urdf"], cache, mesh_files=mesh_files)
    # Finish all conversion before capturing any labeled geometry.
    sources = sorted({obj["source_path"] for record in records for obj in record["objects"]})
    for index, source in enumerate(sources):
        renderer._mesh_usd(source)
        print(
            json.dumps(
                {"phase": "convert_meshes", "completed": index + 1, "expected": len(sources)}
            ),
            flush=True,
        )
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)
    samples = int(config.get("camera_samples_per_scene", 1))
    rig_count = len(capture_rigs(config))
    with (staging / "rejections.jsonl").open("a") as rejection_log:
        for record in records[writer.count :]:
            scene_id = record["scene_id"]
            setup_start = time.perf_counter()
            appearance_rng = np.random.default_rng(
                np.random.SeedSequence([int(config.get("seed", 42)), scene_id, 0])
            )
            renderer.prepare_scene(record["objects"], record["joints"], appearance_rng)
            setup_seconds = time.perf_counter() - setup_start
            capture_start = time.perf_counter()
            all_views = {}
            attempts = []
            for sample in range(samples):
                for attempt in range(
                    int(config.get("acceptance", {}).get("maximum_attempts_per_scene", 100))
                ):
                    rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [int(config.get("seed", 42)), scene_id, sample, attempt, 1]
                        )
                    )
                    renderer.capture_context = {
                        "scene_id": scene_id,
                        "camera_sample": sample,
                        "visibility_attempt": attempt,
                    }
                    views = renderer.capture(record["objects"], rng)
                    for view in views.values():
                        populate_prompts(config, record, view)
                    reason = rejection_reason(config, record, views)
                    if reason:
                        rejection_log.write(
                            json.dumps(
                                {
                                    "scene_id": scene_id,
                                    "camera_sample": sample,
                                    "attempt": attempt,
                                    "reason": reason,
                                }
                            )
                            + "\n"
                        )
                        continue
                    if (config.get("robot") or {}).get("conditional_held_object_prompts", False):
                        for view in views.values():
                            validate_conditional_prompts(
                                {**view, "scene_metadata": record}, required=True
                            )
                    for rig, view in views.items():
                        key = rig if samples == 1 else f"{rig}__sample_{sample:03d}"
                        all_views[key] = view
                    attempts.append(attempt)
                    break
                else:
                    raise RuntimeError(
                        f"Scene {scene_id}, camera sample {sample}: visibility rejection limit exceeded"
                    )
            capture_seconds = time.perf_counter() - capture_start
            write_start = time.perf_counter()
            writer.append(
                scene_id,
                all_views,
                {
                    **record,
                    "render_attempts": attempts,
                    "appearance": renderer.scene_appearance,
                },
            )
            print(
                json.dumps(
                    {
                        "phase": "render",
                        "completed": writer.count,
                        "expected": config["num_scenes"],
                        "completed_views": writer.count * rig_count,
                        "expected_views": config["num_scenes"] * rig_count,
                        "scene_setup_seconds": setup_seconds,
                        "camera_capture_seconds": capture_seconds,
                        "write_seconds": time.perf_counter() - write_start,
                        "visibility_rejections": sum(attempts),
                    }
                ),
                flush=True,
            )
            if stop_requested:
                writer.close()
                print(json.dumps({"phase": "stopped", "completed": writer.count}), flush=True)
                os._exit(75)
    writer.close()
    if writer.count != int(config["num_scenes"]):
        raise RuntimeError("Incomplete render scene count")
    print(json.dumps({"phase": "render_complete", "num_scenes": writer.count}), flush=True)
    # Kit may terminate or segfault during extension teardown. This dedicated
    # worker has committed every shard; the parent validates and promotes data.
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cache", "staging"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        render(args.config, args.cache, args.staging, args.resume)
    except BaseException as exc:  # noqa: BLE001 - preserve a nonzero exit on any failure.
        traceback.print_exc()
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(ANNOTATION_FAILURE_EXIT_CODE if isinstance(exc, UnlabelledGeometryError) else 1)
