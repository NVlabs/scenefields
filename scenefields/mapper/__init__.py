# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Volumetric mapping

`scenefields.mapper` fuses calibrated observations into a persistent 3D map.
Its TSDF stores observed surfaces in sparse voxel blocks; its ESDF provides a
dense signed-distance representation derived from that map. You can render
depth/color/features, extract geometry, and retain mapped instance or semantic
information.

The Python mapper runs on CUDA and consumes RGB-D or LiDAR independently of
SDG and neural perception.

[Repository overview](../../README.md) · [Native mapper](../../cpp_runtime/mapper/README.md)
· [Scene input reference](../../API.md#static-geometry)
· [Runnable inference-to-map example](../../examples/pipelines/README.md)

## Installation

Run commands from the repository root in a CUDA 13 environment:

```bash
python -m pip install -e '.[mapper]'
```

This installs the Torch, Warp, and cuda.core dependencies declared by the
package. A compatible NVIDIA GPU and driver are required. Import the documented
public API from `scenefields.mapper`:

```python
from scenefields.mapper import CameraObservation, Mapper, MapperCfg, Pose
```

## Minimal RGB-D example

This self-contained example integrates a synthetic plane one meter in front of
an identity camera, computes an ESDF, and renders the observed surface. It needs
no dataset or neural model.

```python
import torch
from scenefields.mapper import CameraObservation, Mapper, MapperCfg, Pose

device = "cuda:0"
h, w = 64, 96
config = MapperCfg(
    extent_meters_xyz=(1.28, 1.28, 1.28),
    grid_center=torch.tensor([0.0, 0.0, 1.0]),
    voxel_size=0.02,
    esdf_voxel_size=0.04,
    truncation_distance=0.08,
    num_cameras=1,
    image_height=h,
    image_width=w,
    block_size=4,
    device=device,
)
mapper = Mapper(config)

K = torch.tensor([[[80.0, 0, 47.5],
                   [0, 80.0, 31.5],
                   [0, 0, 1]]], device=device)
pose = Pose.from_matrix(torch.eye(4, device=device).unsqueeze(0))
observation = CameraObservation(
    depth_image=torch.ones((1, h, w), dtype=torch.float32, device=device),
    rgb_image=torch.full((1, h, w, 3), 128, dtype=torch.uint8, device=device),
    intrinsics=K,
    pose=pose,
    depth_to_meter=1.0,
)
mapper.integrate(camera_observation=observation)
esdf = mapper.compute_esdf()
depth, normals, valid = mapper.render(K, pose, (h, w))
```

The first use compiles any missing kernels and can take several minutes for a
new configuration. Later runs reuse the kernel cache. Reuse the mapper and input
buffers for a sequence of observations instead of reconstructing it for every frame.

## Camera input contract

`N` is the configured camera count. All input tensors live on the mapper's CUDA
device, and RGB must be registered to the depth camera.

| Input | Shape and convention |
| --- | --- |
| `depth_image` | `float32[N,H,W]`, optical z depth in meters; zero marks invalid input |
| `rgb_image` | `uint8[N,H,W,3]`, RGB |
| `intrinsics` | `float32[N,3,3]`, effective pinhole calibration |
| `pose` | `Pose` mapping camera optical coordinates to world coordinates |
| Optional `feature_grid` | Channels-last `float16[N,FH,FW,D]`, matching configured feature dimensions |
| Optional `instance_image` | `uint8[N,H,W]`, compact caller-managed instance slots |

Use optical axes x right, y down, z forward. `Pose.from_matrix` accepts
camera-to-world matrices; its quaternion representation is `wxyz`.
`MapperCfg` fixes camera count and image dimensions for preallocated buffers.
Choose workspace extent, grid center, voxel resolution, and depth range for
your scene.

For stereo inference, convert disparity to metric depth using the effective
`fx` and baseline. The neural wrapper's invalid depth is NaN, so use its validity
mask to replace invalid pixels with zero before integration. Intrinsics and
camera poses must correspond to the resolution and crop being integrated.

## Mapping operations

| API | Result |
| --- | --- |
| `mapper.integrate(camera_observation=obs)` | Fuses one batch of camera observations |
| `mapper.integrate(lidar_observation=scan)` | Fuses configured LiDAR observations |
| `mapper.compute_esdf()` | Returns a `VoxelGrid` with signed distances |
| `mapper.render(K, pose, (H,W))` | Returns depth, normals, and validity |
| `mapper.render_color(...)`, `mapper.render_features(...)` | Renders mapped color or features |
| `mapper.extract_mesh()` | Extracts a triangle mesh |
| `mapper.extract_occupied_points(...)`, `mapper.extract_occupied_voxels(...)` | Extracts mapped geometry |
| `mapper.update_static_obstacles(scene)` | Updates the separate nondecaying static channel |
| `mapper.clear_region(...)`, `mapper.reset()` | Clears selected dynamic geometry or the map |

The TSDF resolution controls surface detail. ESDF resolution can be coarser and
its extent can be configured separately. `edt_solver` selects PBA or JFA;
`seeding_method` selects gather or scatter surface seeding. Decay settings
control how old observations lose weight.

## Save and resume a map

```python
from pathlib import Path

checkpoint = Path("runs/map/blocks.pt")
checkpoint.parent.mkdir(parents=True, exist_ok=True)
mapper.save_blocks(checkpoint)
restored = Mapper.load_blocks(checkpoint, config)
```

Block checkpoints preserve active TSDF state, including configured color,
features, and instance state. Load into a compatible `MapperCfg`; incompatible
layout metadata is rejected. Recompute the ESDF after loading. Static obstacles
and current observation buffers are supplied separately.

Map blocks use schema 2.0 (`scenefields.mapper_blocks`). The loader also accepts
`curobo.mapper_blocks`. Map state is separate from perception weights.

## Static geometry, features, and LiDAR

Enable static geometry with `MapperCfg(enable_static=True)`, then pass
`SceneData` containing `StampObstacleData` through `update_static_obstacles`.
The static channel can represent fixed tables, cuboids, meshes, capsules,
cylinders, and voxel SDFs. See the
[static scene contract](../../API.md#static-geometry) for buffers and ownership.

Set feature dimensions and provide a feature grid to fuse descriptors or
semantic scores. `SemanticFilter` can select or exclude geometry using cosine
similarity or categorical argmax. Instance slots are compact registry-owned
IDs, separate from the per-frame visible instance IDs in an SDG dataset.

Detailed guides and executable examples:

- [RGB-D mapping example](../../examples/mapping/rgbd_mapping.py)
- [Feature mapping example](../../examples/mapping/feature_mapping.py)
- [LiDAR mapping example](../../examples/mapping/lidar_mapping.py)
- [Features, semantic filtering, and rendering](../../API.md#features-and-semantic-filtering)
- [Surface-point contract](../../API.md#surface-points)

The RGB-D example reads a Sun3D-style sequence and can save/load block
checkpoints. Install `.[mapper,examples]` to use its data-loading dependencies.
Follow the example's dataset instructions before running it.

## Python-free native runtime

The [C++ mapper runtime](../../cpp_runtime/mapper/README.md) loads AOT artifacts
exported from SceneFields kernels and consumes caller-owned CUDA buffers.
Clients link the installed `SceneFields::mapper_runtime` CMake target.

```bash
python cpp_runtime/mapper/tools/export_mapper_aot.py \
  --config cpp_runtime/mapper/configs/small_mapper.json \
  --out cpp_runtime/mapper/artifacts/small_mapper
```

The artifact configuration fixes image/camera dimensions, map layout, feature
layout, capacities, and GPU architecture. Re-export when these change. The
native runtime supports RGB-D fusion, ESDF, rendering, geometry extraction,
features/semantics, and pose refinement. Static stamping and LiDAR are currently
Python-mapper paths. The native guide documents build/install steps and the
C ABI.
"""

from scenefields.mapper._src.filter_depth import FilterDepth, FilterDepthConfig
from scenefields.mapper._src.geom.data.data_scene import SceneData, StampObstacleData
from scenefields.mapper._src.geom.types import Mesh, VoxelGrid
from scenefields.mapper._src.mapper.extractor_points import OccupiedPoints
from scenefields.mapper._src.mapper.filter_semantic import SemanticFilter
from scenefields.mapper._src.mapper.mapper import Mapper
from scenefields.mapper._src.mapper.mapper_cfg import MapperCfg
from scenefields.mapper._src.mapper.storage import MatchedVoxels, OccupiedVoxels, RenderedFeatures
from scenefields.mapper._src.types.camera import CameraObservation
from scenefields.mapper._src.types.lidar import LidarObservation
from scenefields.mapper._src.types.pose import Pose

__all__ = [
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
]
