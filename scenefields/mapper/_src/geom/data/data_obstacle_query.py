# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-only Warp value-SDF overloads for static obstacle stamping."""

from importlib import import_module

import warp as wp

_MODULES = (
    "scenefields.mapper._src.geom.data.data_cuboid",
    "scenefields.mapper._src.geom.data.data_capsule",
    "scenefields.mapper._src.geom.data.data_cylinder",
    "scenefields.mapper._src.geom.data.data_mesh",
    "scenefields.mapper._src.geom.data.data_voxel",
)

is_obs_enabled = None
load_obstacle_transform = None
compute_local_sdf = None

for _module_path in _MODULES:
    _module = import_module(_module_path)
    is_obs_enabled = wp.func(_module.is_obs_enabled, module=__name__)
    load_obstacle_transform = wp.func(_module.load_obstacle_transform, module=__name__)
    compute_local_sdf = wp.func(_module.compute_local_sdf, module=__name__)

del _module_path, _module
