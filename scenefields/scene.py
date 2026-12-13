# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain scene configuration and optical camera transforms."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml


def file_state(path):
    """Record local file metadata for cache invalidation, without reading its contents."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def validate_transform(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Transform must be a finite 4x4 matrix")
    rotation = value[:3, :3]
    if (
        not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError("Transform must have an orthonormal rotation with determinant +1")
    return value


def pose_matrix(pose):
    if isinstance(pose, (list, np.ndarray)):
        return validate_transform(pose)
    xyz = np.asarray(pose.get("xyz", [0, 0, 0]), dtype=np.float64)
    result = np.eye(4)
    result[:3, 3] = xyz
    if "look_at" in pose:
        z = np.asarray(pose["look_at"], dtype=np.float64) - xyz
        up = np.asarray(pose.get("up", [0, 0, 1]), dtype=np.float64)
        x = np.cross(z, up)
        if np.linalg.norm(z) < 1e-9 or np.linalg.norm(x) < 1e-9:
            raise ValueError("Camera look_at/up directions are degenerate")
        z /= np.linalg.norm(z)
        x /= np.linalg.norm(x)
        result[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    else:
        q = np.asarray(pose.get("quaternion_wxyz", [1, 0, 0, 0]), dtype=np.float64)
        if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
            raise ValueError("quaternion_wxyz must contain four finite nonzero values")
        w, x, y, z = q / np.linalg.norm(q)
        result[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    return validate_transform(result)


def camera_intrinsics(camera):
    raw = camera["intrinsics"]
    k = (
        np.array(
            [[raw["fx"], 0, raw["cx"]], [0, raw["fy"], raw["cy"]], [0, 0, 1]], dtype=np.float64
        )
        if isinstance(raw, dict)
        else np.asarray(raw, dtype=np.float64)
    )
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or abs(k[0, 1]) > 1e-6
    ):
        raise ValueError("Expected finite pinhole intrinsics with positive focal lengths")
    return k


def load_config(path):
    path = Path(path).expanduser().resolve()
    text = path.read_text()
    config = yaml.safe_load(text)
    if not isinstance(config, dict) or config.get("schema_version", 1) != 1:
        raise ValueError("Expected a schema_version: 1 YAML mapping")
    config = json.loads(json.dumps(config))
    config["_config_dir"] = str(path.parent)
    config["_config_text"] = text
    return config


def resolve_path(config, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(config["_config_dir"]) / path).resolve()


def validate_scene(config):
    if config.get("interaction", {}).get("mode", "tabletop_clutter") not in {
        "tabletop_clutter",
        "tabletop_grasp",
    }:
        raise ValueError("interaction.mode must be tabletop_clutter or tabletop_grasp")
    if int(config.get("num_scenes", 0)) <= 0:
        raise ValueError("num_scenes must be positive")
    for field in ("camera_samples_per_scene", "rt_subframes"):
        if field in config and (
            isinstance(config[field], bool)
            or not isinstance(config[field], int)
            or config[field] < 1
        ):
            raise ValueError(f"{field} must be a positive integer")
    robot = config.get("robot")
    if robot:
        if robot.get("conditional_held_object_prompts", False):
            if not robot.get("sphere_prompts", True):
                raise ValueError("Conditional held-object prompts require sphere_prompts")
            count = robot.get("held_object_sphere_count", 32)
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("held_object_sphere_count must be a positive integer")
            for name in (
                "minimum_added_object_sphere_pixels",
                "minimum_added_object_sphere_pixels_half",
            ):
                value = config.get("acceptance", {}).get(name, 1)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
        for field in ("urdf", "curobo_robot_config"):
            path = resolve_path(config, robot[field])
            if not path.is_file():
                raise FileNotFoundError(path)
        pose_matrix(robot.get("base_pose", {}))
    elif config.get("interaction", {}).get("mode", "tabletop_clutter") != "tabletop_clutter":
        raise ValueError("Grasp interaction requires a robot")
    elif config.get("acceptance", {}).get("minimum_robot_pixels_one_view", 0):
        raise ValueError("Robot visibility acceptance requires a robot")
    offset = config.get("environment", {}).get("table", {}).get("placement_surface_offset_m", 0)
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("Table placement_surface_offset_m must be finite and nonnegative")
    for fixed in config.get("environment", {}).get("fixed", []):
        probability = fixed.get("visibility_probability", 1.0)
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not np.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError("Fixed geometry visibility_probability must be finite in [0, 1]")
    ids = []
    for camera in config["cameras"]:
        ids.append(camera["id"])
        if not camera["id"] or "/" in camera["id"]:
            raise ValueError("Camera IDs must be nonempty HDF5 path components")
        if camera.get("kind") not in {"mono", "stereo"}:
            raise ValueError("Camera kind must be mono or stereo")
        hw = camera["resolution_hw"]
        if len(hw) != 2 or min(hw) < 1:
            raise ValueError("Camera resolution_hw must contain positive height and width")
        camera_intrinsics(camera)
        from .sdg.camera import validate_camera_sampling

        validate_camera_sampling(camera)
        pose_matrix(camera.get("T_world_from_camera_optical", camera.get("pose", {})))
        if camera["kind"] == "stereo" and camera.get("baseline_m", 0) <= 0:
            raise ValueError("Stereo baseline_m must be positive")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Provide at least one camera with unique IDs")
    hdris = config.get("appearance", {}).get("hdris", [])
    if not isinstance(hdris, list) or any(
        not isinstance(value, str) or not value.strip() for value in hdris
    ):
        raise ValueError("appearance.hdris must be a list of .hdr or .exr file paths")
    for value in hdris:
        path = resolve_path(config, value)
        if path.suffix.lower() not in {".hdr", ".exr"}:
            raise ValueError(f"appearance.hdris requires .hdr or .exr files: {value}")
        if not path.is_file():
            raise FileNotFoundError(f"appearance.hdris file does not exist: {path}")
    appearance = config.get("appearance", {})
    link_colors = appearance.get("robot_link_colors", {})
    if not isinstance(link_colors, dict) or (link_colors and not config.get("robot")):
        raise ValueError("appearance.robot_link_colors requires a robot and a link mapping")
    for link, palette in link_colors.items():
        if not isinstance(link, str) or not link or not isinstance(palette, dict) or not palette:
            raise ValueError("robot_link_colors maps link names to nonempty named RGB palettes")
        for name, color in palette.items():
            rgb = np.asarray(color, dtype=float)
            if (
                not isinstance(name, str)
                or not name
                or rgb.shape != (3,)
                or not np.isfinite(rgb).all()
                or ((rgb < 0) | (rgb > 1)).any()
            ):
                raise ValueError("robot_link_colors requires named finite RGB colors in [0, 1]")
    for field in ("object_textures", "table_textures"):
        paths = appearance.get(field, [])
        if not isinstance(paths, list) or any(
            not isinstance(value, str) or not value.strip() for value in paths
        ):
            raise ValueError(f"appearance.{field} must be a list of image paths")
        for value in paths:
            path = resolve_path(config, value)
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                raise ValueError(f"appearance.{field} requires PNG or JPEG images: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"appearance.{field} file does not exist: {path}")
    if appearance.get("object_textures") and not appearance.get("random_materials", False):
        raise ValueError("appearance.object_textures requires random_materials: true")
    return config


def capture_rigs(config):
    """Name repeated camera samples without creating more render products."""
    samples = config.get("camera_samples_per_scene", 1)
    if samples == 1:
        return {camera["id"]: camera for camera in config["cameras"]}
    return {
        f"{camera['id']}__sample_{sample:03d}": {
            **camera,
            "id": f"{camera['id']}__sample_{sample:03d}",
            "physical_camera_id": camera["id"],
            "camera_sample_index": sample,
        }
        for sample in range(samples)
        for camera in config["cameras"]
    }
