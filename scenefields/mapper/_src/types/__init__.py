# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observation shape checks for SceneFields and structurally compatible callers."""


def is_camera_observation(value: object) -> bool:
    return all(hasattr(value, field) for field in ("depth_image", "intrinsics", "pose"))


def is_lidar_observation(value: object) -> bool:
    return all(hasattr(value, field) for field in ("range_image", "valid_range_m", "pose"))
