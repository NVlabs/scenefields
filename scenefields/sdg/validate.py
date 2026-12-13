# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate schema, masks, calibration, depth, and scene splits before promotion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scenefields.data import Hdf5Dataset, atomic_json, instance_annotations
from scenefields.scene import validate_transform

from .conditional import CONDITIONAL_FIELDS, validate_conditional_prompts


def _mask_arrays(row, hw):
    """Check masks before boolean indexing, including their semantic agreement."""

    def array(key, kinds):
        value = row[key]
        if value.shape != hw or value.dtype.kind not in kinds:
            dtype = {
                "b": "boolean",
                "iu": "integer",
                "biu": "integer or boolean",
                "f": "floating-point",
            }[kinds]
            raise ValueError(f"{key} must be a {dtype} array of shape {hw}")
        return value

    array("depth_valid", "b")
    semantic = array("semantic_mask", "iu")
    if not np.isin(semantic, [0, 1, 2, 3]).all():
        raise ValueError("semantic_mask must use background/robot/object/environment IDs 0..3")
    instance = array("object_instance_mask", "iu")
    if (instance < 0).any():
        raise ValueError("object_instance_mask must contain nonnegative instance IDs")
    if not np.array_equal(instance > 0, semantic == 2):
        raise ValueError("Object instances must match semantic object pixels exactly")
    for key in ("robot_mask_left", "robot_sphere_mask_left", *CONDITIONAL_FIELDS[:-1]):
        if key in row:
            value = array(key, "biu")
            if not np.isin(value, [0, 1]).all():
                raise ValueError(f"{key} must be binary")
    if "robot_mask_left" in row:
        if not np.array_equal(row["robot_mask_left"] > 0, semantic == 1):
            raise ValueError("Robot mask must match semantic robot pixels exactly")
    elif (semantic == 1).any():
        raise ValueError("Robot semantic pixels require robot_mask_left")
    if "rgb_right" in row:
        right = row["rgb_right"]
        if right.dtype != np.uint8 or right.shape != (*hw, 3):
            raise ValueError("Right RGB shape or dtype differs from left RGB")
        array("disparity_left", "f")
        disparity_valid = array("disparity_valid", "b")
        if (disparity_valid & ~row["depth_valid"]).any():
            raise ValueError("Valid disparity requires valid depth")


def validate(root):
    root = Path(root)
    data = Hdf5Dataset(root)
    scenes = set()
    errors = []
    for index in range(len(data)):
        try:
            row = data[index]
            scenes.add(row["scene_id"])
            rgb = row["rgb_left"]
            depth = row["depth_left"]
            valid = row["depth_valid"]
            if (
                depth.ndim != 2
                or min(depth.shape) < 1
                or depth.dtype.kind != "f"
                or rgb.dtype != np.uint8
                or rgb.shape != (*depth.shape, 3)
            ):
                raise ValueError("RGB/depth shape or dtype differs")
            _mask_arrays(row, depth.shape)
            if not np.isfinite(depth[valid]).all() or np.any(depth[valid] <= 0):
                raise ValueError("Invalid metric depth")
            missing = valid & (row["semantic_mask"] == 0)
            if missing.any():
                raise ValueError(f"Unlabelled rendered geometry: {int(missing.sum())} pixels")
            for eye in ("left", "right"):
                key = f"calibration/T_world_from_{eye}"
                if key in row:
                    validate_transform(row[key])
            if any(obj["category_id"] != 0 for obj in row["instances"]):
                raise ValueError("Only object category 0 is supported")
            if "task_supervision_valid" in row and (
                row["task_supervision_valid"].shape != (3,)
                or row["task_supervision_valid"].dtype.kind != "b"
            ):
                raise ValueError("Expected object/robot/stereo supervision flags")
            if "prompt_available" in row and (
                row["prompt_available"].shape != (1,) or row["prompt_available"].dtype.kind != "b"
            ):
                raise ValueError("Expected one robot prompt availability flag")
            validate_conditional_prompts(
                row,
                required="conditional_robot_prompts" in data.manifest,
            )
            recomputed = instance_annotations(row["object_instance_mask"])
            if len(recomputed) != len(row["instances"]):
                raise ValueError("Instance table does not match mask")
            lookup = {x["instance_id"]: x for x in row["instances"]}
            physical = []
            for obj in recomputed:
                expected = lookup[obj["instance_id"]]
                if obj["bbox_xywh"] != expected["bbox_xywh"] or obj["area"] != expected["area"]:
                    raise ValueError("Boxes/areas must derive from visible masks")
                physical.append(expected["scene_instance_id"])
            if any(x <= 0 for x in physical) or len(set(physical)) != len(physical):
                raise ValueError("Invalid physical instance IDs")
            if "rgb_right" in row:
                d = row["disparity_left"]
                dv = row["disparity_valid"]
                baseline = float(row["calibration/baseline_m"])
                k = row["calibration/K_left"]
                if baseline <= 0 or not np.allclose(k, row["calibration/K_right"]):
                    raise ValueError("Invalid rectified stereo calibration")
                left = row["calibration/T_world_from_left"]
                right = row["calibration/T_world_from_right"]
                if not np.allclose(
                    np.linalg.inv(left) @ right,
                    np.array([[1, 0, 0, baseline], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                    atol=1e-5,
                ):
                    raise ValueError("Stereo eyes are not rigid and rectified")
                if not np.allclose(d[dv], k[0, 0] * baseline / depth[dv], rtol=1e-4):
                    raise ValueError("Disparity/depth units disagree")
        except (ValueError, KeyError) as exc:
            errors.append({"record": index, "error": str(exc)})
    split_path = root / "split.json"
    if split_path.exists():
        split = json.loads(split_path.read_text())
        groups = [set(v) for v in split.values()]
        if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i)):
            errors.append({"error": "Scene leakage across splits"})
        if set().union(*groups) != scenes:
            errors.append({"error": "Splits do not cover scenes"})
    expected = int(data.manifest.get("num_scenes", len(scenes)))
    if len(scenes) != expected:
        errors.append({"error": f"Expected {expected} scenes, found {len(scenes)}"})
    report = {
        "passed": bool(len(data)) and not errors,
        "num_scenes": len(scenes),
        "view_records": len(data),
        "errors": errors,
    }
    atomic_json(root / "validation.json", report)
    return report


def write_file_inventory(root):
    root = Path(root)
    files = {
        str(p.relative_to(root)): {"bytes": p.stat().st_size}
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in {"files.json", "generation_complete.json"}
    }
    atomic_json(root / "files.json", files)
    return files
