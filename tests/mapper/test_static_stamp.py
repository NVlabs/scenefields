# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU smoke and sign checks for the SceneFields-owned obstacle SDFs."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from scenefields import SceneData, StampObstacleData
from scenefields.mapper._src.mapper.kernel.wp_stamp_obstacles import stamp_scene_obstacles
from scenefields.mapper._src.mapper.storage import BlockSparseTSDF, BlockSparseTSDFCfg


def _buffers(kind: str, device: str) -> StampObstacleData:
    inv_pose = torch.tensor([[[0, 0, 0, 1, 0, 0, 0, 0]]], dtype=torch.float32, device=device)
    enable = torch.ones((1, 1), dtype=torch.uint8, device=device)
    count = torch.ones(1, dtype=torch.int32, device=device)
    if kind == "cuboids":
        dims = torch.tensor([[[0.4, 0.4, 0.4, 0]]], dtype=torch.float32, device=device)
        return StampObstacleData(kind, dims, inv_pose, enable, count)
    bounds = torch.tensor([[[0, 0, 0, 0, 0.2, 0.2, 0.2, 0]]], dtype=torch.float32, device=device)
    if kind == "capsules":
        params = torch.tensor([[[0, 0, -0.1, 0, 0, 1, 0.2, 0.1]]], dtype=torch.float32, device=device)
    else:
        params = torch.tensor([[[0.15, 0.3, 0, 0]]], dtype=torch.float32, device=device)
    return StampObstacleData(kind, None, inv_pose, enable, count, params=params, world_bounds=bounds)


def _static_tsdf() -> BlockSparseTSDF:
    return BlockSparseTSDF(
        BlockSparseTSDFCfg(
            max_blocks=128,
            hash_capacity=256,
            voxel_size=0.1,
            truncation_distance=0.2,
            origin=torch.zeros(3),
            grid_shape=(16, 16, 16),
            block_size=4,
            device="cuda:0",
            enable_dynamic=False,
            enable_static=True,
        )
    )


def _assert_signed_static(tsdf: BlockSparseTSDF) -> None:
    blocks = tsdf.export_blocks()
    assert blocks["active_block_coords"].shape[0] > 0
    values = blocks["static_block_data"].float()
    finite = values[torch.isfinite(values)]
    assert finite.numel() > 0
    assert finite.min().item() < -0.02
    assert finite.max().item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["cuboids", "capsules", "cylinders"])
def test_primitive_stamp_matches_analytic_sdf_at_voxel_centers(kind: str) -> None:
    tsdf = _static_tsdf()
    stamp_scene_obstacles(tsdf, SceneData(**{kind: _buffers(kind, "cuda:0")}), debug=False)
    blocks = tsdf.export_blocks()
    coords = blocks["active_block_coords"].float()
    local = torch.arange(64, device="cuda:0")
    local_xyz = torch.stack((local % 4, (local // 4) % 4, local // 16), dim=-1)
    voxel_xyz = (coords[:, None, :] + 2) * 4 + local_xyz[None, :, :]
    world_xyz = (voxel_xyz + 0.5 - 8) * 0.1
    if kind == "cuboids":
        q = world_xyz.abs() - 0.2
        expected = torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.max(dim=-1).values.clamp_max(0)
    elif kind == "capsules":
        nearest_z = world_xyz[..., 2].clamp(-0.1, 0.1)
        delta = world_xyz - torch.stack((
            torch.zeros_like(nearest_z), torch.zeros_like(nearest_z), nearest_z,
        ), dim=-1)
        expected = torch.linalg.vector_norm(delta, dim=-1) - 0.1
    else:
        radial = torch.linalg.vector_norm(world_xyz[..., :2], dim=-1) - 0.15
        axial = world_xyz[..., 2].abs() - 0.15
        q = torch.stack((radial, axial), dim=-1)
        expected = torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.max(dim=-1).values.clamp_max(0)
    actual = blocks["static_block_data"].float()
    finite = torch.isfinite(actual)
    assert finite.any()
    torch.testing.assert_close(actual[finite], expected[finite], atol=1.0e-4, rtol=2.0e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["cuboids", "capsules", "cylinders"])
def test_native_primitive_stamping_has_signed_values(kind: str) -> None:
    tsdf = _static_tsdf()
    scene = SceneData(**{kind: _buffers(kind, "cuda:0")})
    stamp_scene_obstacles(tsdf, scene, debug=False)
    _assert_signed_static(tsdf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_native_voxel_stamping_samples_local_sdf() -> None:
    base = _buffers("cuboids", "cuda:0")
    centers = (torch.arange(4, device="cuda:0") - 1.5) * 0.1
    x, y, z = torch.meshgrid(centers, centers, centers, indexing="ij")
    features = (torch.sqrt(x * x + y * y + z * z) - 0.12).half().reshape(1, 1, 64, 1)
    voxel = StampObstacleData(
        "voxels", base.dims, base.inv_pose, base.enable, base.count,
        params=torch.tensor([[[4, 4, 4, 0.1]]], dtype=torch.float32, device="cuda:0"),
        features=features,
        max_dist=0.2,
    )
    tsdf = _static_tsdf()
    stamp_scene_obstacles(tsdf, SceneData(voxels=voxel), debug=False)
    _assert_signed_static(tsdf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_native_mesh_stamping_uses_owned_warp_mesh() -> None:
    import trimesh

    base = _buffers("cuboids", "cuda:0")
    box = trimesh.creation.box(extents=(0.4, 0.4, 0.4))
    vertices = wp.array(box.vertices, dtype=wp.vec3, device="cuda:0")
    indices = wp.array(box.faces.reshape(-1), dtype=wp.int32, device="cuda:0")
    mesh = wp.Mesh(points=vertices, indices=indices)
    data = StampObstacleData(
        "meshes", base.dims, base.inv_pose, base.enable, base.count,
        mesh_ids=torch.tensor([[mesh.id]], dtype=torch.int64, device="cuda:0"),
        owner=(mesh, vertices, indices),
    )
    tsdf = _static_tsdf()
    stamp_scene_obstacles(tsdf, SceneData(meshes=data), debug=False)
    _assert_signed_static(tsdf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_scene_environment_selects_its_own_obstacle() -> None:
    template = _buffers("cuboids", "cuda:0")
    inv_pose = template.inv_pose.repeat(2, 1, 1)
    inv_pose[0, 0, 0] = 0.4
    inv_pose[1, 0, 0] = -0.4
    data = StampObstacleData(
        "cuboids", template.dims.repeat(2, 1, 1), inv_pose,
        template.enable.repeat(2, 1), template.count.repeat(2),
    )
    scene = SceneData(cuboids=data)
    left, right = _static_tsdf(), _static_tsdf()
    stamp_scene_obstacles(left, scene, env_idx=0, debug=False)
    stamp_scene_obstacles(right, scene, env_idx=1, debug=False)
    left_x = left.export_blocks()["active_block_coords"][:, 0].float().mean()
    right_x = right.export_blocks()["active_block_coords"][:, 0].float().mean()
    assert left_x < right_x
    _assert_signed_static(left)
    _assert_signed_static(right)


def test_structural_scene_compatibility_and_validation() -> None:
    data = _buffers("cuboids", "cpu")
    external = SimpleNamespace(cuboids=SimpleNamespace(**vars(data)))
    scene = SceneData.from_compatible(external)
    assert scene.cuboids.kind == "cuboids"
    assert scene.cuboids.owner is external.cuboids
    assert scene.num_envs == 1
    with pytest.raises(ValueError, match="obstacle counts"):
        StampObstacleData(
            "cuboids", data.dims, data.inv_pose, data.enable,
            torch.tensor([2], dtype=torch.int32),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("kind", ["cuboids", "capsules", "cylinders", "meshes", "voxels"])
def test_direct_curobo_scene_buffers_remain_compatible(kind: str) -> None:
    pytest.importorskip("curobo")
    from curobo.scene import Capsule, Cuboid, Cylinder, Mesh, VoxelGrid
    from curobo.scene import SceneData as CuroboSceneData
    from curobo.types import DeviceCfg

    device = "cuda:0"
    kwargs = {"num_envs": 1, "device_cfg": DeviceCfg(device=torch.device(device))}
    if kind == "voxels":
        kwargs["voxel_cache"] = {"layers": 1, "dims": [0.4] * 3, "voxel_size": 0.1}
    else:
        kwargs[kind[:-1] + "_cache" if kind != "meshes" else "mesh_cache"] = 1
    scene = CuroboSceneData.create_cache(**kwargs)
    pose = [0, 0, 0, 1, 0, 0, 0]
    if kind == "cuboids":
        obstacle = Cuboid(name="box", pose=pose, dims=[0.4] * 3)
    elif kind == "capsules":
        obstacle = Capsule(name="capsule", pose=pose, base=[0, 0, -0.1], tip=[0, 0, 0.1], radius=0.1)
    elif kind == "cylinders":
        obstacle = Cylinder(name="cylinder", pose=pose, radius=0.15, height=0.3)
    elif kind == "meshes":
        import trimesh

        box = trimesh.creation.box(extents=(0.4, 0.4, 0.4))
        obstacle = Mesh(name="mesh", pose=pose, vertices=box.vertices.tolist(), faces=box.faces.reshape(-1).tolist())
    else:
        centers = (torch.arange(4, device=device) - 1.5) * 0.1
        x, y, z = torch.meshgrid(centers, centers, centers, indexing="ij")
        features = (torch.sqrt(x * x + y * y + z * z) - 0.12).half().reshape(-1, 1)
        obstacle = VoxelGrid(
            name="voxel", pose=pose, dims=[0.4] * 3, voxel_size=0.1,
            feature_tensor=features,
        )
    scene.add_obstacle(obstacle)
    tsdf = _static_tsdf()
    stamp_scene_obstacles(tsdf, scene, debug=False)
    _assert_signed_static(tsdf)
