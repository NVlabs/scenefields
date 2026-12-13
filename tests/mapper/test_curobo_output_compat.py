# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional compatibility checks for cuRobo scene consumers."""

import pytest
import torch

from scenefields import Mesh, VoxelGrid


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_local_voxel_grid_builds_curobo_scene_data() -> None:
    pytest.importorskip("curobo")
    from curobo.scene import Scene, SceneData
    from curobo.types import DeviceCfg

    grid = VoxelGrid(
        name="map", pose=[0, 0, 0, 1, 0, 0, 0], dims=[0.2] * 3,
        voxel_size=0.1,
        feature_tensor=torch.zeros((8, 1), dtype=torch.float16, device="cuda:0"),
    )
    scene = SceneData.from_scene_cfg(
        Scene(voxel=[grid]), DeviceCfg(device=torch.device("cuda:0"))
    )
    assert scene.voxels.count.tolist() == [1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_local_mesh_builds_curobo_scene_data() -> None:
    pytest.importorskip("curobo")
    import trimesh
    from curobo.scene import Scene, SceneData
    from curobo.types import DeviceCfg

    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    mesh = Mesh(
        name="map_mesh", pose=[0, 0, 0, 1, 0, 0, 0],
        vertices=box.vertices, faces=box.faces,
    )
    scene = SceneData.from_scene_cfg(
        Scene(mesh=[mesh]), DeviceCfg(device=torch.device("cuda:0"))
    )
    assert scene.meshes.count.tolist() == [1]
