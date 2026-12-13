# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic scenes, neural perception, and mapping with independent imports."""

from importlib import import_module

__version__ = "0.1.0a0"

# Keep the original public mapper imports working during consumer cutover.
# Importing the package itself must not load Torch, Warp, or a simulator.
_MAPPER_NAMES = {
    "Mapper",
    "MapperCfg",
    "FilterDepth",
    "FilterDepthConfig",
    "MatchedVoxels",
    "OccupiedPoints",
    "OccupiedVoxels",
    "RenderedFeatures",
    "SemanticFilter",
    "CameraObservation",
    "LidarObservation",
    "Pose",
    "Mesh",
    "VoxelGrid",
    "SceneData",
    "StampObstacleData",
}
__all__ = sorted(_MAPPER_NAMES)


def __getattr__(name):
    if name in _MAPPER_NAMES:
        value = getattr(import_module("scenefields.mapper"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
