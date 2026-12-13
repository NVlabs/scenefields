# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared cuRobo adapter for SDG and optional inference prompt generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .scene import validate_transform


class RobotConfigurationRejected(RuntimeError):
    """No feasible robot state was found for this scene sampling attempt."""


class RobotGeometry:
    """FK/IK and collision checks using the current nvidia-curobo API."""

    def __init__(
        self,
        robot_config,
        *,
        urdf=None,
        device="cuda:0",
        scene=None,
        max_batch_size=128,
        tool_link=None,
        seed=42,
    ):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import DeviceCfg

        self.device = device
        path = Path(robot_config).resolve()
        config = yaml.safe_load(path.read_text())
        robot = config.get("robot_cfg", config)
        kin = robot.get("kinematics", robot)
        if urdf is not None:
            kin["urdf_path"] = str(Path(urdf).resolve())
        elif "urdf_path" in kin and not Path(kin["urdf_path"]).is_absolute():
            kin["urdf_path"] = str((path.parent / kin["urdf_path"]).resolve())
        if isinstance(kin.get("collision_spheres"), str):
            sphere_path = Path(kin["collision_spheres"])
            if not sphere_path.is_absolute():
                sphere_path = path.parent / sphere_path
            raw = yaml.safe_load(sphere_path.read_text())
            kin["collision_spheres"] = raw.get("collision_spheres", raw)
        if tool_link is not None:
            kin["tool_frames"] = [tool_link]
        self.config = InverseKinematicsCfg.create(
            robot=robot,
            scene_model=scene,
            self_collision_check=True,
            collision_cache={"cuboid": 64, "mesh": 64} if scene is not None else None,
            device_cfg=DeviceCfg(device=device),
            max_batch_size=max_batch_size,
            use_cuda_graph=False,
            random_seed=int(seed),
            num_seeds=32,
        )
        self.ik = InverseKinematics(self.config)
        self.joint_names = list(self.ik.joint_names)
        self.tool_link = tool_link or self.ik.tool_frames[0]
        if self.tool_link not in self.ik.tool_frames:
            raise ValueError(f"Tool {self.tool_link} is not in cuRobo tool_frames")
        self.default_joints = self.ik.default_joint_position.reshape(-1).detach().cpu().numpy()

    def _state(self, joints):
        import torch
        from curobo.types import JointState

        if isinstance(joints, dict):
            unknown = set(joints) - set(self.joint_names)
            if unknown:
                raise ValueError(f"Unknown active joints: {sorted(unknown)}")
            joints = [
                joints.get(n, float(q)) for n, q in zip(self.joint_names, self.default_joints)
            ]
        q = torch.as_tensor(joints, device=self.device, dtype=torch.float32).reshape(
            -1, len(self.joint_names)
        )
        if not torch.isfinite(q).all():
            raise ValueError("Nonfinite joints")
        return JointState.from_position(q, joint_names=self.joint_names)

    def forward(self, joints):
        return self.ik.compute_kinematics(self._state(joints))

    def full_joints(self, joints):
        state = self.ik.get_full_js(self._state(joints))
        values = state.position.detach().cpu().numpy().reshape(-1, len(state.joint_names))[0]
        return dict(zip(state.joint_names, map(float, values)))

    def sample_joints(self, count=1):
        q = self.ik.sample_configs(count)
        if len(q) < count:
            raise RobotConfigurationRejected("Insufficient collision-free robot configurations")
        return q.detach().cpu().numpy()

    def valid_joints(self, joints):
        q = self._state(joints).position.reshape(-1, 1, len(self.joint_names))
        rollout = self.ik.core.auxiliary_rollout
        self.ik.disable_tool_pose_tracking()
        self.ik.disable_joint_position_tracking()
        try:
            rollout.update_batch_size(len(q))
            metrics = rollout.compute_metrics_from_action(q)
            return (
                metrics.costs_and_constraints.get_feasible(
                    include_all_hybrid=False, sum_horizon=True
                )
                .reshape(-1)
                .detach()
                .cpu()
                .numpy()
            )
        finally:
            self.ik.enable_tool_pose_tracking()
            self.ik.enable_joint_position_tracking()

    def update_world(self, scene):
        import torch
        from curobo.scene import Scene

        # cuRobo caches mesh geometry by obstacle name. SDG reuses slot names
        # while changing assets/scales, so those meshes must be rebuilt.
        torch.cuda.synchronize(self.device)
        meshes = self.ik.scene_collision_checker.data.meshes
        if meshes is not None:
            meshes.clear(clear_warp_cache=True)
        self.ik.update_world(Scene.create(scene) if isinstance(scene, dict) else scene)

    def solve(self, transforms):
        import torch
        from curobo.types import GoalToolPose, Pose

        transforms = np.asarray(transforms).reshape(-1, 4, 4)
        for transform in transforms:
            validate_transform(transform)
        pose = Pose.from_matrix(
            torch.as_tensor(transforms, device=self.device, dtype=torch.float32)
        )
        result = self.ik.solve_pose(GoalToolPose.from_poses({self.tool_link: pose}, num_goalset=1))
        return result

    def tool_transform(self, joints):
        state = self.forward(joints)
        return state.tool_poses.get_link_pose(self.tool_link).get_numpy_matrix().reshape(-1, 4, 4)

    def sphere_mask(
        self, joints, K, T_world_from_camera_optical, image_hw, *, T_world_from_robot=None
    ):
        spheres = self.forward(joints).get_link_spheres()
        if spheres is None:
            raise ValueError("Robot configuration contains no collision spheres")
        spheres = spheres.detach().cpu().numpy().reshape(-1, 4).copy()
        base = np.eye(4) if T_world_from_robot is None else validate_transform(T_world_from_robot)
        transform = np.linalg.inv(validate_transform(T_world_from_camera_optical)) @ base
        spheres[:, :3] = spheres[:, :3] @ transform[:3, :3].T + transform[:3, 3]
        return rasterize_spheres(spheres, K, image_hw[1], image_hw[0])


def rasterize_spheres(spheres_camera, k, width, height, near=0.01):
    """Pinhole ray/sphere silhouettes, extracted from the existing SDG helper."""
    mask = np.zeros((height, width), np.uint8)
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    for x, y, z, r in np.asarray(spheres_camera, dtype=np.float64):
        if r <= 0 or z + r < near:
            continue
        if z > r:
            denom = z * z - r * r
            ux = (x * z + np.array([-1, 1]) * r * np.sqrt(x * x + denom)) / denom * fx + cx
            vy = (y * z + np.array([-1, 1]) * r * np.sqrt(y * y + denom)) / denom * fy + cy
            x0 = max(0, int(np.floor(ux[0])))
            x1 = min(width, int(np.ceil(ux[1])) + 1)
            y0 = max(0, int(np.floor(vy[0])))
            y1 = min(height, int(np.ceil(vy[1])) + 1)
        else:
            x0, y0, x1, y1 = 0, 0, width, height
        if x0 >= x1 or y0 >= y1:
            continue
        xx = (np.arange(x0, x1, dtype=float) - cx)[None, :] / fx
        yy = (np.arange(y0, y1, dtype=float) - cy)[:, None] / fy
        norm = xx * xx + yy * yy + 1.0
        dot = xx * x + yy * y + z
        disc = dot * dot - norm * (x * x + y * y + z * z - r * r)
        far = (dot + np.sqrt(np.maximum(disc, 0))) / norm
        mask[y0:y1, x0:x1] |= ((disc >= 0) & (far >= near)).astype(np.uint8)
    return mask
