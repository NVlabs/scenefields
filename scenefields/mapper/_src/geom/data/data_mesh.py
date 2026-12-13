# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-only obstacle value-SDF query and Warp data layout."""

import warp as wp

from scenefields.mapper._src.geom.data.helper_pose import get_obs_idx, load_transform_from_inv_pose


@wp.struct
class MeshDataWarp:
    """Warp struct for mesh obstacle data.

    Attributes:
        mesh_ids: Warp mesh handles for BVH queries. Shape: (num_envs * max_n,).
        dims: Bounding box dimensions [x, y, z, pad]. Shape: (num_envs * max_n, 4).
        world_bounds: World AABB [center_xyz, pad, extent_xyz, pad].
        inv_pose: Inverse pose [x, y, z, qw, qx, qy, qz, pad]. Shape: (num_envs * max_n, 8).
        enable: Enable flag per mesh. 1 = active, 0 = disabled.
        n_per_env: Number of active meshes per environment.
        max_n: Maximum meshes per environment.
        num_envs: Number of environments.
        max_dist: Maximum query distance for mesh SDF.
    """

    mesh_ids: wp.array(dtype=wp.uint64)
    dims: wp.array2d(dtype=wp.float32)
    inv_pose: wp.array2d(dtype=wp.float32)
    enable: wp.array(dtype=wp.uint8)
    n_per_env: wp.array(dtype=wp.int32)
    max_n: wp.int32
    num_envs: wp.int32
    max_dist: wp.float32




def is_obs_enabled(
    obs_set: MeshDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
) -> wp.bool:
    """Check if a mesh obstacle is enabled.

    Args:
        obs_set: Warp struct for mesh data.
        env_idx: Environment index.
        local_idx: Local index of the mesh within the environment.

    Returns:
        True if the mesh is enabled, False otherwise.
    """
    if local_idx >= obs_set.n_per_env[env_idx]:
        return False
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return obs_set.enable[flat_idx] == wp.uint8(1)


def load_obstacle_transform(
    obs_set: MeshDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
) -> wp.transform:
    """Load world-to-local transform for a mesh obstacle.

    The returned transform converts world-frame points to local-frame.
    Use wp.transform_point(t, world_pt) to transform points.
    Use wp.transform_vector(wp.transform_inverse(t), grad_local) for gradients.

    Args:
        obs_set: Warp struct for mesh data.
        env_idx: Environment index.
        local_idx: Local index of the mesh within the environment.

    Returns:
        wp.transform for world-to-local transformation.
    """
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    return load_transform_from_inv_pose(obs_set.inv_pose, flat_idx)


def compute_local_sdf(
    obs_set: MeshDataWarp,
    env_idx: wp.int32,
    local_idx: wp.int32,
    local_pt: wp.vec3,
) -> wp.float32:
    """Compute SDF value for a mesh obstacle (no gradient).

    The query point must already be in the obstacle's local frame.
    Use load_obstacle_transform() and wp.transform_point() to transform
    world-frame points before calling this function.

    Args:
        obs_set: Warp struct for mesh data.
        env_idx: Environment index.
        local_idx: Local index of the mesh within the environment.
        local_pt: Query point in obstacle local frame.

    Returns:
        Signed distance: negative inside, positive outside.
    """
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    mesh_id = obs_set.mesh_ids[flat_idx]

    # calculate max_distance based on bounding box of the mesh so that we
    # can make sure even very interior points can be accounted for.
    bounding_box_size = wp.vec3(obs_set.dims[flat_idx,0],
    obs_set.dims[flat_idx,1],
    obs_set.dims[flat_idx,2])
    max_distance = wp.length(bounding_box_size) * 0.5

    # Query mesh for closest point
    result = wp.mesh_query_point(mesh_id, local_pt, max_distance)

    if not result.result:
        return max_distance

    # Get closest point on mesh surface
    cl_pt = wp.mesh_eval_position(mesh_id, result.face, result.u, result.v)
    dis_length = wp.length(cl_pt - local_pt)

    # Signed distance: negative inside, positive outside
    return dis_length * result.sign
