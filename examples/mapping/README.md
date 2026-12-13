<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Mapping examples

These examples integrate calibrated depth or LiDAR observations without running
the SceneFields perception model. They use CUDA for mapping and optionally Viser
for interactive inspection. Dataset download instructions and further options
are in each script's opening documentation and `--help` output.

| Example | Input | Outputs |
| --- | --- | --- |
| [rgbd_mapping.py](rgbd_mapping.py) | Sun3D RGB-D sequence and camera poses | TSDF, ESDF, mesh, renders, and saved map blocks |
| [feature_mapping.py](feature_mapping.py) | Sun3D RGB-D and C-RADIO features | Fused features, PCA visualization, and text queries |
| [lidar_mapping.py](lidar_mapping.py) | Oxford Spires LiDAR and optional images | TSDF, mesh, and optional features and ESDF |

```bash
python examples/mapping/rgbd_mapping.py --root data/sun3d/sequence --visualize
python examples/mapping/feature_mapping.py --root data/sun3d/sequence --visualize
python examples/mapping/lidar_mapping.py --help
```

Feature examples download a separate C-RADIO model. Dataset and model downloads
are governed by their respective terms.

For a small self-contained example, start with the
[mapper README](../../scenefields/mapper/__init__.py).
For predicted stereo depth, use the [pipeline](../pipelines/README.md).
See [API.md](../../API.md#mapping) for filtering, feature rendering, static
geometry, and surface-point queries.
