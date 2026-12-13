# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Borrowed GPU buffers for mapper obstacle stamping.

The public scene format uses the same tensor layout as cuRobo SceneData while
building SceneFields-owned Warp structs at launch time. A compatible external
scene can be passed directly without importing its Python classes here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import warp as wp

from scenefields.mapper._src.geom.data.data_capsule import CapsuleDataWarp
from scenefields.mapper._src.geom.data.data_cuboid import CuboidDataWarp
from scenefields.mapper._src.geom.data.data_cylinder import CylinderDataWarp
from scenefields.mapper._src.geom.data.data_mesh import MeshDataWarp
from scenefields.mapper._src.geom.data.data_voxel import VoxelDataWarp

_KINDS = ("cuboids", "capsules", "cylinders", "meshes", "voxels")
_WARP_TYPES = {
    "cuboids": CuboidDataWarp,
    "capsules": CapsuleDataWarp,
    "cylinders": CylinderDataWarp,
    "meshes": MeshDataWarp,
    "voxels": VoxelDataWarp,
}


@dataclass
class StampObstacleData:
    """One obstacle type's packed GPU buffers, borrowed for stamping."""

    kind: str
    dims: torch.Tensor | None
    inv_pose: torch.Tensor
    enable: torch.Tensor
    count: torch.Tensor
    params: torch.Tensor | None = None
    world_bounds: torch.Tensor | None = None
    mesh_ids: torch.Tensor | None = None
    features: torch.Tensor | None = None
    max_dist: float = 100.0
    owner: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"unknown obstacle kind: {self.kind}")
        if self.inv_pose.ndim != 3 or self.inv_pose.shape[-1] != 8:
            raise ValueError("inv_pose must have shape [env, capacity, 8]")
        self.num_envs, self.max_n = self.inv_pose.shape[:2]
        required = (
            ("inv_pose", self.inv_pose, (self.num_envs, self.max_n, 8), torch.float32),
            ("enable", self.enable, (self.num_envs, self.max_n), torch.uint8),
            ("count", self.count, (self.num_envs,), torch.int32),
        )
        for name, tensor, shape, dtype in required:
            self._check(name, tensor, shape, dtype)
        if self.kind in ("cuboids", "meshes", "voxels"):
            self._check("dims", self.dims, (self.num_envs, self.max_n, 4), torch.float32)
        if self.kind in ("capsules", "cylinders"):
            self._check("world_bounds", self.world_bounds, (self.num_envs, self.max_n, 8), torch.float32)
        if torch.any(self.count < 0) or torch.any(self.count > self.max_n):
            raise ValueError("obstacle counts must lie within buffer capacity")

        if self.kind == "capsules":
            self._check("params", self.params, (self.num_envs, self.max_n, 8), torch.float32)
        elif self.kind in ("cylinders", "voxels"):
            self._check("params", self.params, (self.num_envs, self.max_n, 4), torch.float32)
        if self.kind == "meshes":
            self._check("mesh_ids", self.mesh_ids, (self.num_envs, self.max_n), torch.int64)
        if self.kind == "voxels":
            if self.features is None or self.features.ndim != 4:
                raise ValueError("voxel features must have shape [env, capacity, voxels, 1]")
            self._check(
                "features",
                self.features,
                (self.num_envs, self.max_n, self.features.shape[2], 1),
                torch.float16,
            )

    def _check(
        self, name: str, tensor: torch.Tensor | None, shape: tuple[int, ...], dtype: torch.dtype
    ) -> None:
        if tensor is None or tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(f"{name} must have shape {shape} and dtype {dtype}")
        if tensor.device != self.inv_pose.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {self.inv_pose.device}")

    @classmethod
    def from_compatible(cls, kind: str, data: Any) -> StampObstacleData:
        """Borrow buffers from a structurally compatible scene's obstacle set."""
        return cls(
            kind=kind,
            dims=getattr(data, "dims", None),
            inv_pose=data.inv_pose,
            enable=data.enable,
            count=data.count,
            params=getattr(data, "params", None),
            world_bounds=getattr(data, "world_bounds", None),
            mesh_ids=getattr(data, "mesh_ids", None),
            features=getattr(data, "features", None),
            max_dist=float(getattr(data, "max_esdf_distance", getattr(data, "max_dist", 100.0))),
            owner=data,
        )

    def to_warp(self):
        """Create a local Warp struct whose arrays borrow these tensors."""
        result = _WARP_TYPES[self.kind]()
        if self.kind in ("cuboids", "meshes", "voxels"):
            result.dims = wp.from_torch(self.dims.view(-1, 4), dtype=wp.float32)
        result.inv_pose = wp.from_torch(self.inv_pose.view(-1, 8), dtype=wp.float32)
        result.enable = wp.from_torch(self.enable.view(-1), dtype=wp.uint8)
        result.n_per_env = wp.from_torch(self.count.view(-1), dtype=wp.int32)
        result.max_n = self.max_n
        result.num_envs = self.num_envs
        if self.kind in ("capsules", "cylinders", "voxels"):
            width = 8 if self.kind == "capsules" else 4
            result.params = wp.from_torch(self.params.view(-1, width), dtype=wp.float32)
        if self.kind == "meshes":
            result.mesh_ids = wp.from_torch(self.mesh_ids.view(-1), dtype=wp.uint64)
            result.max_dist = self.max_dist
        if self.kind == "voxels":
            result.features = wp.from_torch(self.features.view(-1), dtype=wp.float16)
            result.n_voxels_per_layer = self.features.shape[2]
            result.max_dist = self.max_dist
        return result


@dataclass
class SceneData:
    """A mapper scene of optional cuboid, capsule, cylinder, mesh, and voxel buffers."""

    cuboids: StampObstacleData | None = None
    capsules: StampObstacleData | None = None
    cylinders: StampObstacleData | None = None
    meshes: StampObstacleData | None = None
    voxels: StampObstacleData | None = None
    owner: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        environment_counts = {data.num_envs for data in self.get_valid_data()}
        if len(environment_counts) > 1:
            raise ValueError("all obstacle buffers must have the same environment count")

    def get_valid_data(self) -> list[StampObstacleData]:
        return [getattr(self, kind) for kind in _KINDS if getattr(self, kind) is not None]

    @property
    def num_envs(self) -> int:
        data = self.get_valid_data()
        return data[0].num_envs if data else 1

    @classmethod
    def from_compatible(cls, scene: Any) -> SceneData:
        """Accept SceneFields or cuRobo-style scene buffers without importing cuRobo."""
        if isinstance(scene, cls):
            return scene
        return cls(
            **{
                kind: StampObstacleData.from_compatible(kind, data)
                for kind in _KINDS
                if (data := getattr(scene, kind, None)) is not None
            },
            owner=scene,
        )
