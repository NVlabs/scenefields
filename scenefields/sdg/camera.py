# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optical camera jitter and full-orbit sampling around a scene target."""

import numpy as np
from scipy.spatial.transform import Rotation

from scenefields.scene import pose_matrix


def _bounds(settings, name, default):
    value = np.asarray(settings.get(name, default), dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all() or value[0] > value[1]:
        raise ValueError(f"Invalid random_view.{name} bounds")
    return value


def _extent(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError(f"Invalid {name}: expected three finite nonnegative extents")
    return value


def validate_camera_sampling(camera):
    settings = camera.get("random_view")
    if settings is not None:
        if not isinstance(settings, dict):
            raise ValueError("random_view must be a mapping")
        radius = _bounds(settings, "radius_m", [0.5, 1.8])
        elevation = _bounds(settings, "elevation_deg", [5, 85])
        if radius[0] <= 0 or elevation[0] <= -90 or elevation[1] >= 90:
            raise ValueError("Camera orbit needs positive radius and elevation inside (-90,90)")
        _bounds(settings, "azimuth_deg", [-180, 180])
        _bounds(settings, "roll_deg", [-180, 180])
        target = np.asarray(settings.get("target_xyz_m", [0, 0, 0.3]), dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Invalid random_view target")
        _extent(settings.get("target_jitter_xyz_m", [0.15] * 3), "random_view target jitter")
    jitter = camera.get("jitter", {})
    _extent(jitter.get("translation_xyz_m", [0, 0, 0]), "camera translation jitter")
    _extent(jitter.get("rotation_xyz_deg", [0, 0, 0]), "camera rotation jitter")


def sample_camera_pose(camera, rng):
    validate_camera_sampling(camera)
    settings = camera.get("random_view")
    if settings is not None:
        radius = _bounds(settings, "radius_m", [0.5, 1.8])
        elevation = _bounds(settings, "elevation_deg", [5, 85])
        azimuth = rng.uniform(*np.deg2rad(_bounds(settings, "azimuth_deg", [-180, 180])))
        # Uniform solid angle rather than oversampling the pole.
        elev = np.arcsin(rng.uniform(*np.sin(np.deg2rad(elevation))))
        distance = rng.uniform(*radius)
        target = np.asarray(settings.get("target_xyz_m", [0, 0, 0.3]), dtype=float)
        extent = np.asarray(settings.get("target_jitter_xyz_m", [0.15, 0.15, 0.15]), dtype=float)
        target = target + rng.uniform(-extent, extent)
        eye = target + distance * np.array(
            [np.cos(elev) * np.cos(azimuth), np.cos(elev) * np.sin(azimuth), np.sin(elev)]
        )
        matrix = pose_matrix(dict(xyz=eye.tolist(), look_at=target.tolist()))
        roll = rng.uniform(*_bounds(settings, "roll_deg", [-180, 180]))
        matrix[:3, :3] = matrix[:3, :3] @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        return matrix
    matrix = pose_matrix(camera.get("T_world_from_camera_optical", camera.get("pose", {})))
    jitter = camera.get("jitter", {})
    translation = np.asarray(jitter.get("translation_xyz_m", [0, 0, 0]))
    angles = np.asarray(jitter.get("rotation_xyz_deg", [0, 0, 0]))
    matrix[:3, 3] += rng.uniform(-translation, translation)
    matrix[:3, :3] = (
        matrix[:3, :3]
        @ Rotation.from_euler("xyz", rng.uniform(-angles, angles), degrees=True).as_matrix()
    )
    return matrix
