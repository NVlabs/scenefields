# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapping pose: position in meters and a wxyz quaternion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from scenefields.mapper._src.geom.transform import (
    torch_matrix_to_quaternion,
    torch_quaternion_to_matrix,
)


@dataclass
class Pose:
    """A camera, LiDAR, or obstacle transform with optional batch dimensions."""

    position: torch.Tensor
    quaternion: Optional[torch.Tensor] = None
    normalize_rotation: bool = False

    def __post_init__(self) -> None:
        if self.position.ndim == 1:
            self.position = self.position.unsqueeze(0)
        if self.quaternion is None:
            self.quaternion = torch.zeros(
                (*self.position.shape[:-1], 4),
                dtype=self.position.dtype,
                device=self.position.device,
            )
            self.quaternion[..., 0] = 1.0
        elif self.quaternion.ndim == 1:
            self.quaternion = self.quaternion.unsqueeze(0)
        if self.position.shape[:-1] != self.quaternion.shape[:-1]:
            raise ValueError("position and quaternion batch dimensions must match")
        if self.position.shape[-1] != 3 or self.quaternion.shape[-1] != 4:
            raise ValueError("pose position must end in 3 and quaternion in 4")
        if self.normalize_rotation:
            self.quaternion = torch.nn.functional.normalize(self.quaternion, dim=-1)

    @property
    def device(self) -> torch.device:
        return self.position.device

    @property
    def shape(self) -> torch.Size:
        return self.position.shape

    @property
    def batch_size(self) -> int:
        return self.position.shape[0]

    def clone(self) -> Pose:
        return Pose(self.position.clone(), self.quaternion.clone())

    def copy_(self, other: Pose) -> Pose:
        self.position.copy_(other.position)
        self.quaternion.copy_(other.quaternion)
        return self

    def to(self, device=None, device_cfg=None) -> Pose:
        options = device_cfg.as_torch_dict() if device_cfg is not None else {"device": device}
        self.position = self.position.to(**options)
        self.quaternion = self.quaternion.to(**options)
        return self

    def stack(self, other: Pose) -> Pose:
        return Pose(
            torch.vstack((self.position, other.position)),
            torch.vstack((self.quaternion, other.quaternion)),
        )

    def get_rotation_matrix(self) -> torch.Tensor:
        return torch_quaternion_to_matrix(self.quaternion)

    def get_matrix(self) -> torch.Tensor:
        matrix = torch.eye(4, dtype=self.position.dtype, device=self.device).expand(
            *self.position.shape[:-1], 4, 4
        ).clone()
        matrix[..., :3, :3] = self.get_rotation_matrix()
        matrix[..., :3, 3] = self.position
        return matrix

    @classmethod
    def from_matrix(cls, matrix: torch.Tensor) -> Pose:
        """Construct a pose from a homogeneous local-to-world transform."""
        matrix = torch.as_tensor(matrix)
        if matrix.shape[-2:] != (4, 4):
            raise ValueError("pose matrix must end in 4 by 4")
        return cls(
            matrix[..., :3, 3].contiguous(),
            torch_matrix_to_quaternion(matrix[..., :3, :3].contiguous()),
        )

    def inverse(self) -> Pose:
        quaternion = self.quaternion.clone()
        quaternion[..., 1:] *= -1
        quaternion = quaternion / self.quaternion.square().sum(dim=-1, keepdim=True)
        rotation = torch_quaternion_to_matrix(quaternion)
        position = -(rotation @ self.position.unsqueeze(-1)).squeeze(-1)
        return Pose(position, quaternion)

    def batch_transform_points(self, points: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[0] != self.batch_size:
            raise ValueError("points must have shape [batch, count, 3]")
        rotation = self.get_rotation_matrix()
        return points @ rotation.transpose(-1, -2) + self.position[:, None, :]

    def tolist(self, q_xyzw: bool = False) -> list[float]:
        position = self.position.cpu().squeeze().tolist()
        quaternion = self.quaternion.cpu().squeeze().tolist()
        if q_xyzw:
            quaternion = [*quaternion[1:], quaternion[0]]
        return position + quaternion

    @classmethod
    def from_list(
        cls,
        pose: list[float],
        *,
        device: torch.device | str = "cpu",
        q_xyzw: bool = False,
    ) -> Pose:
        if len(pose) != 7:
            raise ValueError("pose must contain three positions and four quaternion values")
        quaternion = [pose[6], *pose[3:6]] if q_xyzw else pose[3:]
        return cls(
            torch.as_tensor(pose[:3], dtype=torch.float32, device=device),
            torch.as_tensor(quaternion, dtype=torch.float32, device=device),
        )
