# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SceneFields-owned observation and pose inputs."""

import math

import torch

from scenefields import CameraObservation, LidarObservation, Pose


def test_pose_inverse_and_camera_pointcloud_projection() -> None:
    angle = math.pi / 2
    pose = Pose(
        position=torch.tensor([1.0, 2.0, 3.0]),
        quaternion=torch.tensor([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]),
    )
    identity = pose.get_matrix() @ pose.inverse().get_matrix()
    torch.testing.assert_close(identity, torch.eye(4).unsqueeze(0), atol=1e-6, rtol=0)

    observation = CameraObservation(
        depth_image=torch.ones((1, 2, 2)),
        intrinsics=torch.eye(3).unsqueeze(0),
        depth_to_meter=1.0,
        pose=pose,
    )
    points = observation.get_pointcloud(project_to_pose=True)
    torch.testing.assert_close(points[0, 0], torch.tensor([1.0, 2.0, 4.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(points[0, 1], torch.tensor([1.0, 3.0, 4.0]), atol=1e-6, rtol=0)


def test_observation_clone_keeps_scene_fields_pose() -> None:
    pose = Pose(torch.zeros((1, 3)), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    camera = CameraObservation(depth_image=torch.ones((1, 2, 2)), pose=pose)
    lidar = LidarObservation(range_image=torch.ones((1, 1, 2)), pose=pose)
    assert isinstance(camera.clone().pose, Pose)
    assert isinstance(lidar.clone().pose, Pose)
