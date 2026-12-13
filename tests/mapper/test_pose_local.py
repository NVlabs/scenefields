# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pose conversions used by the standalone camera examples."""

import math

import pytest
import torch

from scenefields import Pose


@pytest.mark.parametrize("angle", [0.0, 0.5, math.pi / 2, math.pi - 1.0e-5])
def test_pose_matrix_round_trip(angle: float) -> None:
    quaternion = torch.tensor([math.cos(angle / 2), 0, 0, math.sin(angle / 2)])
    pose = Pose(torch.tensor([1.0, 2.0, 3.0]), quaternion)
    restored = Pose.from_matrix(pose.get_matrix())
    torch.testing.assert_close(restored.get_matrix(), pose.get_matrix(), atol=1.0e-5, rtol=1.0e-5)


def test_pose_matrix_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="4 by 4"):
        Pose.from_matrix(torch.eye(3))


def test_pose_optional_quaternion_normalization() -> None:
    pose = Pose(torch.zeros(3), torch.tensor([2.0, 0.0, 0.0, 0.0]), normalize_rotation=True)
    torch.testing.assert_close(pose.quaternion, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
