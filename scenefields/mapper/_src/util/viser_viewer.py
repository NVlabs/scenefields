# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small map-only Viser adapter used by the standalone examples."""

from __future__ import annotations

import numpy as np

from scenefields.mapper._src.types.pose import Pose


class MappingViewer:
    """Display map point clouds, camera frames, and images without robot state."""

    def __init__(self, connect_ip: str = "0.0.0.0", connect_port: int = 8080):
        import viser

        self._server = viser.ViserServer(host=connect_ip, port=connect_port)
        self._server.scene.add_grid("/ground_plane", width=20, height=20)

    def add_point_cloud(
        self,
        pointcloud: np.ndarray,
        colors=(200, 200, 200),
        point_size: float = 0.005,
        name: str = "pointcloud",
    ):
        return self._server.scene.add_point_cloud(
            name=name, points=pointcloud, colors=colors, point_size=point_size
        )

    def add_frame(self, frame_name: str, frame_pose: Pose, scale: float = 0.2):
        return self._server.scene.add_frame(
            frame_name,
            position=frame_pose.position.detach().cpu().squeeze().numpy(),
            wxyz=frame_pose.quaternion.detach().cpu().squeeze().numpy(),
        )

    def add_image(
        self,
        image: np.ndarray,
        render_width: float,
        render_height: float,
        pose: Pose,
        name: str = "image",
    ):
        return self._server.scene.add_image(
            name=name,
            image=image,
            render_width=render_width,
            render_height=render_height,
            position=pose.position.detach().cpu().squeeze().numpy(),
            wxyz=pose.quaternion.detach().cpu().squeeze().numpy(),
        )
