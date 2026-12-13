# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare cuRobo scenes, render in Isaac, validate, and atomically promote."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from scenefields.data import DatasetWriter, atomic_json, write_split
from scenefields.scene import capture_rigs, file_state, load_config, resolve_path, validate_scene

from . import PREPARATION_FORMAT
from .isaac import ANNOTATION_FAILURE_EXIT_CODE
from .validate import validate, write_file_inventory


def _render_with_restarts(command, environment, staging, completed):
    """Reset Kit after a persistent annotation failure; never skip a scene."""
    import h5py

    stalled = 0
    for attempt in range(13):
        result = subprocess.run(command, env=environment, check=False)
        if result.returncode == 0:
            return
        if result.returncode != ANNOTATION_FAILURE_EXIT_CODE or attempt == 12:
            result.check_returncode()
        count = 0
        for path in (Path(staging) / "shards").glob("scenes_*.h5*"):
            with h5py.File(path, "r") as stream:
                count += int(stream.attrs["valid_scenes"])
        stalled = stalled + 1 if count <= completed else 0
        if stalled >= 3:
            result.check_returncode()
        completed = count
        print(
            json.dumps(
                {
                    "phase": "renderer_restart",
                    "restart": attempt + 1,
                    "completed_scenes": count,
                    "reason": "persistent annotation mismatch",
                    "consecutive_failures_without_progress": stalled,
                }
            ),
            flush=True,
        )


def generate(config_path, *, resume=False, robot_python=None, cache=None):
    config = validate_scene(load_config(config_path))
    destination = resolve_path(config, config["output"])
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    staging = destination.with_name(destination.name + ".staging")
    cache = (
        Path(cache).resolve()
        if cache is not None
        else destination.with_name(destination.name + ".cache")
    )
    cache.mkdir(parents=True, exist_ok=True)
    prepared = cache / "preparation.json"
    needs_prepare = True
    if resume and prepared.exists():
        state = json.loads(prepared.read_text())
        if state.get("format") != PREPARATION_FORMAT:
            raise ValueError("Unsupported preparation format; prepare a fresh cache and dataset")
        needs_prepare = (
            state["config_text"] != config["_config_text"]
            or any(
                not Path(p).is_file() or file_state(p) != h
                for p, h in state["source_files"].items()
            )
            or not (cache / "poses.jsonl").is_file()
            or file_state(cache / "poses.jsonl") != state["pose_catalog"]
        )
        if needs_prepare:
            raise ValueError("Preparation configuration, assets, or pose catalog changed")
    if needs_prepare:
        python = robot_python or config.get("environments", {}).get("robot_python", sys.executable)
        env = os.environ.copy()
        env["PYTHONPATH"] = (
            str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "scenefields.sdg.prepare",
                "--config",
                str(Path(config_path).resolve()),
                "--cache",
                str(cache),
            ],
            env=env,
            check=True,
        )
    state = json.loads(prepared.read_text())
    if state.get("format") != PREPARATION_FORMAT:
        raise ValueError("Unsupported preparation format; prepare a fresh cache and dataset")
    if (config.get("robot") or {}).get("conditional_held_object_prompts", False):
        from .conditional import prepared_object_spheres

        for line in (cache / "poses.jsonl").read_text().splitlines():
            record = json.loads(line)
            if "held_object_spheres_world" not in record:
                raise ValueError(
                    "Conditional prompts require a newly prepared pose catalog; "
                    "rerun without --resume using a fresh cache/output"
                )
            prepared_object_spheres(record)
    manifest = {
        "rigs": capture_rigs(config),
        "num_scenes": config["num_scenes"],
        "config_text": config["_config_text"],
        "source_files": state["source_files"],
        "pose_catalog": state["pose_catalog"],
        "semantic_ids": {"background": 0, "robot": 1, "object": 2, "environment": 3},
        "detection_categories": {"object": 0},
        "task_order": ["object", "robot", "stereo"],
        "prompt_order": ["robot"],
    }
    if (config.get("robot") or {}).get("conditional_held_object_prompts", False):
        manifest["conditional_robot_prompts"] = {
            "robot_only": {"prior": "robot_sphere_mask_left", "target": "robot_mask_left"},
            "robot_plus_held_object": {
                "prior": "robot_with_held_object_sphere_mask_left",
                "target": "robot_with_held_object_mask_left",
            },
            "object_target": "object_instance_mask (unchanged for both prompts)",
            "split_rule": "All prompt variants of an RGB/physical scene share its split",
        }
    if "render_source_upgrade" in state:
        manifest["render_source_upgrade"] = state["render_source_upgrade"]
    writer = DatasetWriter(
        staging, manifest, shard_size=int(config.get("shard_size", 128)), resume=resume
    )
    writer.close()
    python = config.get("environments", {}).get("isaac_python", sys.executable)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[2]) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    _render_with_restarts(
        [
            str(python),
            "-m",
            "scenefields.sdg.render_worker",
            "--config",
            str(Path(config_path).resolve()),
            "--cache",
            str(cache),
            "--staging",
            str(staging),
            "--resume",
        ],
        environment,
        staging,
        writer.count,
    )
    write_split(staging, seed=int(config.get("seed", 42)), **config.get("splits", {}))
    report = validate(staging)
    if not report["passed"]:
        raise ValueError(f"Dataset failed validation: {report['errors'][:3]}")
    write_file_inventory(staging)
    atomic_json(staging / "generation_complete.json", report)
    staging.replace(destination)
    print(json.dumps({"phase": "complete", "dataset": str(destination), **report}), flush=True)
    return destination
