# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-only obstacle value-SDF query and Warp data layout."""

import warp as wp

from scenefields.mapper._src.geom.data.helper_pose import get_obs_idx, load_transform_from_inv_pose


@wp.struct
class CuboidDataWarp:
    """Warp struct for cuboid obstacle data.

    Attributes:
        dims: Full extents [x_length, y_length, z_length, pad]. Shape: (num_envs * max_n, 4).
            Note: SDF functions divide by 2 at runtime to get half_extents.
        world_bounds: World AABB [center_xyz, pad, extent_xyz, pad].
        inv_pose: Inverse pose [x, y, z, qw, qx, qy, qz, pad]. Shape: (num_envs * max_n, 8).
        enable: Enable flag per cuboid. 1 = active, 0 = disabled.
        n_per_env: Number of active cuboids per environment.
        max_n: Maximum cuboids per environment.
        num_envs: Number of environments.
    """

    dims: wp.array2d(dtype=wp.float32)
    inv_pose: wp.array2d(dtype=wp.float32)
    enable: wp.array(dtype=wp.uint8)
    n_per_env: wp.array(dtype=wp.int32)
    max_n: wp.int32
    num_envs: wp.int32




def is_obs_enabled(
    obs_set: CuboidDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
) -> wp.bool:
    """Check if a cuboid obstacle is enabled.

    Args:
        obs_set: Warp struct for cuboid data.
        env_idx: Environment index.
        local_idx: Local index of the cuboid within the environment.

    Returns:
        True if the cuboid is enabled, False otherwise.
    """
    if local_idx >= obs_set.n_per_env[env_idx]:
        return False
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return obs_set.enable[flat_idx] == wp.uint8(1)


def load_obstacle_transform(
    obs_set: CuboidDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
) -> wp.transform:
    """Load world-to-local transform for a cuboid obstacle.

    The returned transform converts world-frame points to local-frame.
    Use wp.transform_point(t, world_pt) to transform points.
    Use wp.transform_vector(wp.transform_inverse(t), grad_local) for gradients.

    Args:
        obs_set: Warp struct for cuboid data.
        env_idx: Environment index.
        local_idx: Local index of the cuboid within the environment.

    Returns:
        wp.transform for world-to-local transformation.
    """
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return load_transform_from_inv_pose(obs_set.inv_pose, flat_idx)


def compute_local_sdf(
    obs_set: CuboidDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
    local_pt: wp.vec3,
) -> wp.float32:
    """Compute SDF value for a cuboid obstacle (no gradient).

    The query point must already be in the obstacle's local frame.
    Use load_obstacle_transform() and wp.transform_point() to transform
    world-frame points before calling this function.

    Args:
        obs_set: Warp struct for cuboid data.
        env_idx: Environment index.
        local_idx: Local index of the cuboid within the environment.
        local_pt: Query point in obstacle local frame.

    Returns:
        Signed distance: negative inside, positive outside.
    """
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)

    # Load half-extents as scalars (avoid vec3 construction)
    hx = obs_set.dims[flat_idx, 0] * 0.5
    hy = obs_set.dims[flat_idx, 1] * 0.5
    hz = obs_set.dims[flat_idx, 2] * 0.5

    # Signed distance components along each axis
    qx = wp.abs(local_pt[0]) - hx
    qy = wp.abs(local_pt[1]) - hy
    qz = wp.abs(local_pt[2]) - hz

    # Clamped components for outside distance
    cx = wp.max(qx, 0.0)
    cy = wp.max(qy, 0.0)
    cz = wp.max(qz, 0.0)

    outside_dist = wp.sqrt(cx * cx + cy * cy + cz * cz)
    return outside_dist + wp.min(wp.max(qx, wp.max(qy, qz)), 0.0)
