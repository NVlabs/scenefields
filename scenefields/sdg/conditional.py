# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired robot-only and robot-plus-held-object prompt/target supervision."""

import numpy as np

from scenefields.robot import rasterize_spheres

CONDITIONAL_FIELDS = (
    "held_object_mask_left",
    "held_object_sphere_mask_left",
    "robot_with_held_object_mask_left",
    "robot_with_held_object_sphere_mask_left",
    "held_object_present",
)


def prepared_object_spheres(record):
    interaction = record.get("interaction")
    if interaction:
        target = interaction.get("target_scene_instance_id")
        if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
            raise ValueError("Held interaction requires a positive target_scene_instance_id")
        if "objects" in record and sum(
            obj["scene_instance_id"] == target for obj in record["objects"]
        ) != 1:
            raise ValueError("Held interaction must identify exactly one physical object")
    spheres = np.asarray(record.get("held_object_spheres_world", []), dtype=float)
    if not spheres.size:
        spheres = np.empty((0, 4))
    if spheres.ndim != 2 or spheres.shape[1] != 4:
        raise ValueError("Object spheres must be Nx4 world-space values")
    if interaction and not len(spheres):
        raise ValueError("Held-object conditional supervision requires object spheres")
    if not interaction and len(spheres):
        raise ValueError("Empty-gripper scenes cannot contain object spheres")
    if not np.isfinite(spheres).all() or (spheres[:, 3] <= 0).any():
        raise ValueError("Object spheres must be finite with positive radii")
    return spheres.copy()


def half_resolution_mask(mask):
    """Match nearest-neighbor resize to H//2, W//2, including odd image sizes."""
    h, w = mask.shape
    if min(h, w) < 2:
        raise ValueError("Conditional prompts require images of at least two pixels per axis")
    return mask[np.ix_(np.arange(h // 2) * h // (h // 2), np.arange(w // 2) * w // (w // 2))]


def held_object_mask(record, view):
    interaction = record.get("interaction") or {}
    target = interaction.get("target_scene_instance_id")
    ids = [v["instance_id"] for v in view["instances"] if v["scene_instance_id"] == target]
    return np.isin(view["object_instance_mask"], ids).astype(np.uint8)


def add_conditional_prompts(record, view):
    spheres = prepared_object_spheres(record)
    held = held_object_mask(record, view)
    transform = np.linalg.inv(view["calibration/T_world_from_left"])
    spheres[:, :3] = spheres[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    h, w = held.shape
    sphere_mask = rasterize_spheres(spheres, view["calibration/K_left"], w, h)
    view.update(
        held_object_mask_left=held,
        held_object_sphere_mask_left=sphere_mask,
        robot_with_held_object_mask_left=np.maximum(view["robot_mask_left"], held).astype(np.uint8),
        robot_with_held_object_sphere_mask_left=np.maximum(
            view["robot_sphere_mask_left"], sphere_mask
        ).astype(np.uint8),
        held_object_present=np.asarray(bool(record.get("interaction")), dtype=bool),
    )


def validate_conditional_prompts(row, *, required=False):
    if not required and not any(key in row for key in CONDITIONAL_FIELDS):
        return
    missing = set(CONDITIONAL_FIELDS) - row.keys()
    if missing:
        raise ValueError(f"Missing conditional prompt fields: {sorted(missing)}")
    shape = np.asarray(row["object_instance_mask"]).shape
    if len(shape) != 2:
        raise ValueError("Expected HxW conditional masks")
    for key in (*CONDITIONAL_FIELDS[:-1], "robot_mask_left", "robot_sphere_mask_left"):
        value = np.asarray(row[key])
        if value.shape != shape or not np.isin(value, [0, 1]).all():
            raise ValueError(f"{key} must be a binary HxW mask")
    present = np.asarray(row["held_object_present"])
    if present.shape != () or present.dtype != np.bool_:
        raise ValueError("held_object_present must be a scalar boolean")
    held = row["held_object_mask_left"] > 0
    robot = row["robot_mask_left"] > 0
    sphere = row["robot_sphere_mask_left"] > 0
    obj_sphere = row["held_object_sphere_mask_left"] > 0
    if np.any(held & robot) or np.any(held & (row["object_instance_mask"] == 0)):
        raise ValueError("Held object must remain an object, disjoint from the robot-only mask")
    if not np.array_equal(row["robot_with_held_object_mask_left"] > 0, robot | held):
        raise ValueError("Conditional target must be exactly robot union held object")
    if not np.array_equal(row["robot_with_held_object_sphere_mask_left"] > 0, sphere | obj_sphere):
        raise ValueError("Combined prior must be exactly robot union object spheres")
    if not bool(row["held_object_present"]) and (held.any() or obj_sphere.any()):
        raise ValueError("Empty-gripper scenes cannot contain held masks or object spheres")
    if "scene_metadata" in row:
        metadata = row["scene_metadata"]
        prepared_object_spheres(metadata)
        if bool(metadata.get("interaction")) != bool(present):
            raise ValueError("Held-object presence disagrees with the physical scene")
        if not np.array_equal(held, held_object_mask(metadata, row) > 0):
            raise ValueError("Held mask must identify exactly the interaction target")

    if held.any() and np.array_equal(sphere | obj_sphere, sphere):
        raise ValueError("Different held targets require distinguishable sphere priors")
    if held.any() and np.array_equal(
        half_resolution_mask(sphere | obj_sphere), half_resolution_mask(sphere)
    ):
        raise ValueError("Paired priors must remain distinguishable at half resolution")
