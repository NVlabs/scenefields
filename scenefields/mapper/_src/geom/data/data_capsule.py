# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-only obstacle value-SDF query and Warp data layout."""

import warp as wp

from scenefields.mapper._src.geom.data.helper_pose import get_obs_idx, load_transform_from_inv_pose


@wp.struct
class CapsuleDataWarp:
    """Warp tensor views for capsule obstacle queries."""

    params: wp.array2d(dtype=wp.float32)
    inv_pose: wp.array2d(dtype=wp.float32)
    enable: wp.array(dtype=wp.uint8)
    n_per_env: wp.array(dtype=wp.int32)
    max_n: wp.int32
    num_envs: wp.int32



_SDF_EPS = 1.0e-6

def is_obs_enabled(obs_set: CapsuleDataWarp, env_idx: wp.int32, local_idx: wp.int32) -> wp.bool:
    """Return whether a capsule slot is loaded and enabled."""
    if local_idx >= obs_set.n_per_env[env_idx]:
        return False
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return obs_set.enable[flat_idx] == wp.uint8(1)


def load_obstacle_transform(
    obs_set: CapsuleDataWarp, env_idx: wp.int32, local_idx: wp.int32
) -> wp.transform:
    """Load the world-to-capsule transform."""
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return load_transform_from_inv_pose(obs_set.inv_pose, flat_idx)


@wp.func
def _capsule_delta(
    obs_set: CapsuleDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
    local_pt: wp.vec3,
) -> wp.vec4:
    """Return point-to-segment delta xyz and capsule radius."""
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    ax = obs_set.params[flat_idx, 0]
    ay = obs_set.params[flat_idx, 1]
    az = obs_set.params[flat_idx, 2]
    axis_x = obs_set.params[flat_idx, 3]
    axis_y = obs_set.params[flat_idx, 4]
    axis_z = obs_set.params[flat_idx, 5]
    segment_length = obs_set.params[flat_idx, 6]
    pax = local_pt[0] - ax
    pay = local_pt[1] - ay
    paz = local_pt[2] - az
    segment_t = wp.float32(0.0)
    if segment_length > _SDF_EPS:
        segment_t = wp.clamp(
            pax * axis_x + pay * axis_y + paz * axis_z,
            0.0,
            segment_length,
        )
    return wp.vec4(
        pax - segment_t * axis_x,
        pay - segment_t * axis_y,
        paz - segment_t * axis_z,
        obs_set.params[flat_idx, 7],
    )


def compute_local_sdf(
    obs_set: CapsuleDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
    local_pt: wp.vec3,
) -> wp.float32:
    """Compute exact signed distance to a local-frame capsule."""
    delta = _capsule_delta(obs_set, env_idx, local_idx, local_pt)
    return wp.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]) - delta[3]
