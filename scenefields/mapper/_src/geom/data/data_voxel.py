# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-only obstacle value-SDF query and Warp data layout."""

import warp as wp

from scenefields.mapper._src.geom.data.helper_pose import get_obs_idx, load_transform_from_inv_pose


@wp.struct
class VoxelDataWarp:
    """Warp struct for voxel grid (ESDF) obstacle data.

    Attributes:
        params: Grid parameters [dims_x, dims_y, dims_z, voxel_size]. Shape: (num_envs * max_n, 4).
        dims: World bounding box [x, y, z, pad] in meters. Shape: (num_envs * max_n, 4).
        inv_pose: Inverse pose [x, y, z, qw, qx, qy, qz, pad]. Shape: (num_envs * max_n, 8).
        enable: Enable flag per grid. 1 = active, 0 = disabled.
        features: Flattened ESDF values for all grids (float16 for memory efficiency).
        n_per_env: Number of active grids per environment.
        n_voxels_per_layer: Number of voxels per grid layer.
        max_n: Maximum grids per environment.
        num_envs: Number of environments.
        max_dist: Maximum ESDF distance (unobserved value).
    """

    params: wp.array2d(dtype=wp.float32)
    dims: wp.array2d(dtype=wp.float32)
    inv_pose: wp.array2d(dtype=wp.float32)
    enable: wp.array(dtype=wp.uint8)
    features: wp.array(dtype=wp.float16)
    n_per_env: wp.array(dtype=wp.int32)
    n_voxels_per_layer: wp.int32
    max_n: wp.int32
    num_envs: wp.int32
    max_dist: wp.float32



@wp.func
def world_to_voxel_idx(
    local_pt: wp.vec3,
    grid_dims: wp.vec3i,
    voxel_size: wp.float32,
) -> wp.vec3i:
    """Convert local point to voxel grid indices."""
    offset_x = wp.float32(grid_dims[0]) * voxel_size * 0.5
    offset_y = wp.float32(grid_dims[1]) * voxel_size * 0.5
    offset_z = wp.float32(grid_dims[2]) * voxel_size * 0.5

    ix = wp.int32((local_pt[0] + offset_x) / voxel_size)
    iy = wp.int32((local_pt[1] + offset_y) / voxel_size)
    iz = wp.int32((local_pt[2] + offset_z) / voxel_size)

    return wp.vec3i(ix, iy, iz)


@wp.func
def voxel_idx_to_flat(idx: wp.vec3i, grid_dims: wp.vec3i) -> wp.int32:
    """Convert 3D voxel index to flat array index.

    Uses C-order (row-major) indexing to match PyTorch tensor layout.
    For tensor shape (nx, ny, nz), z varies fastest in memory.

    Args:
        idx: Voxel index (x, y, z).
        grid_dims: Grid dimensions (nx, ny, nz).

    Returns:
        Flat index into the 1D feature array.
    """
    # C-order: flat = x * ny * nz + y * nz + z
    return idx[0] * grid_dims[1] * grid_dims[2] + idx[1] * grid_dims[2] + idx[2]


@wp.func
def is_voxel_valid(idx: wp.vec3i, grid_dims: wp.vec3i) -> wp.bool:
    """Check if voxel index is within grid bounds."""
    return (
        idx[0] >= 0
        and idx[0] < grid_dims[0]
        and idx[1] >= 0
        and idx[1] < grid_dims[1]
        and idx[2] >= 0
        and idx[2] < grid_dims[2]
    )


@wp.func
def sample_voxel_sdf(
    features: wp.array(dtype=wp.float16),
    layer_start_idx: wp.int32,
    idx: wp.vec3i,
    grid_dims: wp.vec3i,
    default_val: wp.float32,
) -> wp.vec2:
    """Sample SDF value from voxel grid at given index (nearest neighbor).

    Reads float16 from storage and converts to float32 for computation.

    Returns:
        vec2(sdf_value, valid_flag) where valid_flag is 1.0 if in-bounds, 0.0 otherwise.
    """
    if not is_voxel_valid(idx, grid_dims):
        return wp.vec2(default_val, 0.0)

    flat_idx = voxel_idx_to_flat(idx, grid_dims)
    access_idx = layer_start_idx + flat_idx

    # Bounds check on features array
    if access_idx < 0:# or access_idx >= features.shape[0]:
        assert False, "Access index is negative"
    if access_idx >= features.shape[0]:
        assert False, "Access index is out of bounds"
    #    return wp.vec2(default_val, 0.0)

    return wp.vec2(wp.float32(features[access_idx]), 1.0)




@wp.func
def sample_voxel_sdf_value(
    features: wp.array(dtype=wp.float16),
    layer_start_idx: wp.int32,
    local_pt: wp.vec3,
    grid_dims: wp.vec3i,
    voxel_size: wp.float32,
    default_val: wp.float32,
) -> wp.float32:
    """Value-only trilinear SDF sampling with the source boundary policy."""
    if grid_dims[0] < 2 or grid_dims[1] < 2 or grid_dims[2] < 2:
        voxel_idx = world_to_voxel_idx(local_pt, grid_dims, voxel_size)
        result = sample_voxel_sdf(features, layer_start_idx, voxel_idx, grid_dims, default_val)
        return result[0]

    inv_voxel = 1.0 / voxel_size
    vx = local_pt[0] * inv_voxel + wp.float32(grid_dims[0]) * 0.5 - 0.5
    vy = local_pt[1] * inv_voxel + wp.float32(grid_dims[1]) * 0.5 - 0.5
    vz = local_pt[2] * inv_voxel + wp.float32(grid_dims[2]) * 0.5 - 0.5
    x0 = wp.int32(wp.floor(vx))
    y0 = wp.int32(wp.floor(vy))
    z0 = wp.int32(wp.floor(vz))
    fx = vx - wp.float32(x0)
    fy = vy - wp.float32(y0)
    fz = vz - wp.float32(z0)

    weighted_sum = wp.float32(0.0)
    weight_sum = wp.float32(0.0)
    for dx in range(2):
        wx = 1.0 - fx
        if dx == 1:
            wx = fx
        for dy in range(2):
            wy = 1.0 - fy
            if dy == 1:
                wy = fy
            for dz in range(2):
                wz = 1.0 - fz
                if dz == 1:
                    wz = fz
                sample = sample_voxel_sdf(
                    features,
                    layer_start_idx,
                    wp.vec3i(x0 + dx, y0 + dy, z0 + dz),
                    grid_dims,
                    default_val,
                )
                weight = wx * wy * wz * sample[1]
                weighted_sum += sample[0] * weight
                weight_sum += weight
    if weight_sum <= 0.0:
        return default_val
    return weighted_sum / weight_sum


def is_obs_enabled(
    obs_set: VoxelDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
) -> wp.bool:
    """Check if a voxel grid obstacle is enabled.

    Args:
        obs_set: Warp struct for voxel data.
        env_idx: Environment index.
        local_idx: Local index of the grid within the environment.

    Returns:
        True if the voxel grid is enabled, False otherwise.
    """
    if local_idx >= obs_set.n_per_env[env_idx]:
        return False
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return obs_set.enable[flat_idx] == wp.uint8(1)


def load_obstacle_transform(
    obs_set: VoxelDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
) -> wp.transform:
    """Load world-to-local transform for a voxel grid obstacle.

    The returned transform converts world-frame points to local-frame.
    Use wp.transform_point(t, world_pt) to transform points.
    Use wp.transform_vector(wp.transform_inverse(t), grad_local) for gradients.

    Args:
        obs_set: Warp struct for voxel data.
        env_idx: Environment index.
        local_idx: Local index of the grid within the environment.

    Returns:
        wp.transform for world-to-local transformation.
    """
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return load_transform_from_inv_pose(obs_set.inv_pose, flat_idx)


def compute_local_sdf(
    obs_set: VoxelDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
    local_pt: wp.vec3,
) -> wp.float32:
    """Compute SDF value for a voxel grid obstacle using trilinear interpolation.

    The query point must already be in the obstacle's local frame.
    Use load_obstacle_transform() and wp.transform_point() to transform
    world-frame points before calling this function.

    Uses trilinear interpolation for smooth SDF values between voxel centers.

    Args:
        obs_set: Warp struct for voxel data.
        env_idx: Environment index.
        local_idx: Local index of the grid within the environment.
        local_pt: Query point in obstacle local frame.

    Returns:
        ESDF value (negative inside, positive outside).
    """
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)

    dims_x = wp.int32(obs_set.params[flat_idx, 0])
    dims_y = wp.int32(obs_set.params[flat_idx, 1])
    dims_z = wp.int32(obs_set.params[flat_idx, 2])
    voxel_size = obs_set.params[flat_idx, 3]
    grid_dims = wp.vec3i(dims_x, dims_y, dims_z)

    layer_start_idx = flat_idx * obs_set.n_voxels_per_layer

    result = sample_voxel_sdf_value(
        obs_set.features, layer_start_idx, local_pt, grid_dims, voxel_size, obs_set.max_dist
    )

    return result
