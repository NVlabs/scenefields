# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit held-object prompts in the preparation environment, before rendering."""

import json

import numpy as np

from scenefields.scene import validate_transform

from .assets import asset_mesh


def prepare_held_object_spheres(record, *, count=32, cache=None):
    """Fit once per metric asset, then apply the final object's scale and pose.

    The deterministic cuRobo voxel fit may use a convex hull for thin shells.
    Reject failed fits rather than accepting its stochastic surface fallback.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("held_object_sphere_count must be a positive integer")
    interaction = record.get("interaction")
    if not interaction:
        record["held_object_spheres_world"] = []
        return
    target_id = interaction.get("target_scene_instance_id")
    targets = [obj for obj in record["objects"] if obj["scene_instance_id"] == target_id]
    if len(targets) != 1:
        raise ValueError("Held interaction must identify exactly one physical object")
    target = targets[0]
    scale = float(target["scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Held-object scale must be finite and positive")
    transform = validate_transform(target["T_world_from_object"])
    key = (
        target["source_path"],
        json.dumps(target.get("source_files", {}), sort_keys=True),
        target["asset_id"],
        target["unit_scale"],
        count,
    )
    cache = {} if cache is None else cache
    if key not in cache:
        from curobo._src.geom.sphere_fit.fit_spheres import fit_spheres_to_mesh
        from curobo._src.geom.sphere_fit.types import SphereFitType

        fit = fit_spheres_to_mesh(
            asset_mesh(target), num_spheres=count, fit_type=SphereFitType.VOXEL
        )
        if fit.debug_info["fallback_used"]:
            raise ValueError("Held-object voxel sphere fitting failed")
        spheres = np.column_stack(
            (fit.centers.detach().cpu().numpy(), fit.radii.detach().cpu().numpy())
        )
        if not len(spheres) or not np.isfinite(spheres).all() or (spheres[:, 3] <= 0).any():
            raise ValueError("Held-object fit requires finite spheres with positive radii")
        cache[key] = (spheres, dict(fit.debug_info))
    local, info = cache[key]
    world = local.copy() * scale
    world[:, :3] = world[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    record["held_object_spheres_world"] = world.tolist()
    record["held_object_sphere_fit"] = info
