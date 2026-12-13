# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-only obstacle value-SDF query and Warp data layout."""

import warp as wp

from scenefields.mapper._src.geom.data.helper_pose import get_obs_idx, load_transform_from_inv_pose


@wp.struct
class CylinderDataWarp:
    """Warp tensor views for cylinder obstacle queries."""

    params: wp.array2d(dtype=wp.float32)
    inv_pose: wp.array2d(dtype=wp.float32)
    enable: wp.array(dtype=wp.uint8)
    n_per_env: wp.array(dtype=wp.int32)
    max_n: wp.int32
    num_envs: wp.int32



def is_obs_enabled(obs_set: CylinderDataWarp, env_idx: wp.int32, local_idx: wp.int32) -> wp.bool:
    """Return whether a cylinder slot is loaded and enabled."""
    if local_idx >= obs_set.n_per_env[env_idx]:
        return False
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return obs_set.enable[flat_idx] == wp.uint8(1)


def load_obstacle_transform(
    obs_set: CylinderDataWarp, env_idx: wp.int32, local_idx: wp.int32
) -> wp.transform:
    """Load the world-to-cylinder transform."""
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return load_transform_from_inv_pose(obs_set.inv_pose, flat_idx)


def compute_local_sdf(
    obs_set: CylinderDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
    local_pt: wp.vec3,
) -> wp.float32:
    """Compute exact signed distance to a finite local-Z cylinder."""
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    radial_distance = wp.sqrt(local_pt[0] * local_pt[0] + local_pt[1] * local_pt[1])
    radial_delta = radial_distance - obs_set.params[flat_idx, 0]
    axial_delta = wp.abs(local_pt[2]) - 0.5 * obs_set.params[flat_idx, 1]
    outside_radial = wp.max(radial_delta, 0.0)
    outside_axial = wp.max(axial_delta, 0.0)
    outside_distance = wp.sqrt(outside_radial * outside_radial + outside_axial * outside_axial)
    return outside_distance + wp.min(wp.max(radial_delta, axial_delta), 0.0)
