<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# API overview

SceneFields combines shared stereo perception, TSDF/ESDF mapping, and synthetic
data generation. Each subsystem can be used independently.
See [examples](examples/README.md) for runnable workflows.

## Perception

```python
from scenefields.neural import SharedPredictor

predict = SharedPredictor(robot="yam", device="cuda")
result = predict(left_rgb, right_rgb, calibration={"K": K, "baseline_m": 0.06})
disparity = result["disparity"]
depth = result["depth_m"]
object_masks = result["mask_probabilities"]["object"]
robot_mask = result["mask_probabilities"]["robot"]
```

Use synchronized, rectified RGB images. Calibration must match the image
resolution; the baseline is in meters. Without calibration, the model returns
disparity in pixels. Detection boxes are normalized xyxy coordinates, and mask
probabilities are pasted into image coordinates.

`StereoPredictor` and `SegmentationPredictor` expose individual tasks from the
same checkpoint. Supported robot heads are `yam`, `flexiv_enlight`,
`flexiv_rizon4`, `franka`, `franka_robotiq85`, `piper`, `ur10`,
`ur10_robotiq140`, and `ur10_robotiq85`.

The optional `robot_sphere` argument is a binary support mask shaped
`B × (H // 2) × (W // 2)`. `None` selects image-only robot detection. A supplied
prior determines the robot ROI; an empty prior produces an invalid ROI.
The prior describes projected robot geometry, not visible ground-truth masks.

Download the checkpoint with `python download_checkpoint.py`. Override its
location with `SCENEFIELDS_CHECKPOINT` or the predictor's checkpoint argument.
The inference checkpoint includes weights, configuration, nine robot heads,
and stereo BatchNorm banks; it contains no optimizer or training state.

See the [perception example](examples/perception/README.md) and
[model card](https://huggingface.co/nvidia/scenefields).

### TensorRT export

Build the plugins and engines on the target GPU with its TensorRT installation:

```bash
cmake -S cpp_runtime/neural/plugins/segmentation -B build/perception_plugins \
  -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release
cmake --build build/perception_plugins -j4
python -m scenefields.neural.shared_export --robot yam --batches 1 \
  --plugin-library build/perception_plugins/libscenefields_perception.so \
  --output build/scenefields-model
```

The bundle contains separate `with_prior` and `without_prior` engines. Exports
use 720p inputs; FP16 with FP32 stability protection is the default. Validate
accuracy on representative inputs after export. See the
[native perception runtime](cpp_runtime/neural/README.md) for C++ integration.

## Mapping

```python
from scenefields.mapper import CameraObservation, Mapper, MapperCfg, Pose

mapper = Mapper(config)
observation = CameraObservation(
    depth_image=depth,        # float32 [N, H, W], optical z depth in meters
    rgb_image=rgb,            # uint8 [N, H, W, 3], registered to depth
    intrinsics=intrinsics,   # float32 [N, 3, 3]
    pose=Pose.from_matrix(camera_to_world),
    depth_to_meter=1.0,
)
mapper.integrate(camera_observation=observation)
esdf = mapper.compute_esdf()
mesh = mapper.extract_mesh()
rendered_depth, normals, valid = mapper.render(intrinsics, observation.pose, (H, W))
```

Construct `MapperCfg` for the workspace, voxel sizes, camera count, image shape,
and CUDA device. Observation tensors must live on that device. Camera optical
axes are x right, y down, z forward; poses map camera coordinates into world
coordinates. Invalid depth is zero. `Pose` quaternions use wxyz order.
Reuse a mapper across observations to accumulate a persistent map.

| Operation | Purpose |
| --- | --- |
| `integrate(camera_observation=...)` | Fuse calibrated RGB-D observations |
| `integrate(lidar_observation=...)` | Fuse a `LidarObservation` |
| `compute_esdf()` | Derive a signed-distance grid from the map |
| `render(...)`, `render_color(...)` | Raycast depth, normals, optional color, and validity |
| `extract_mesh()` | Extract a triangle mesh |
| `extract_occupied_voxels()` | Extract observed occupied voxels |
| `extract_occupied_points(sample_budget=...)` | Sample surface points |
| `save_blocks(path)`, `load_blocks(path)` | Persist and restore compatible map blocks |

See the [mapper README](scenefields/mapper/__init__.py) for a complete minimal
example, [mapping examples](examples/mapping/README.md) for sequences, and the
[pipeline](examples/pipelines/README.md) to integrate model predictions.

### Features and semantic filtering

Set `MapperCfg.feature_dim` and supply `CameraObservation.feature_grid` to
fuse feature vectors. Categorical features should use one-hot evidence rather
than scalar class IDs. Latent features can use cosine-similarity filtering.

```python
from scenefields.mapper import SemanticFilter

selected = SemanticFilter(target=feature_vector, mode="only", min_similarity=0.8)
mesh = mapper.extract_mesh(semantic_filter=selected)
esdf = mapper.compute_esdf(semantic_filter=selected)
rendered = mapper.render_features(intrinsics, pose, image_shape=(H, W))
features = rendered.features(channels=slice(0, 32))
```

Filters select outputs without modifying the TSDF. `mode="exclude"` retains
nonmatching geometry. Unknown semantics are rejected by `only` and retained by
`exclude`; `require_argmax=True` selects categorical targets. Feature rendering
returns compact surface references: gather required features before integrating,
clearing, or recycling map blocks.

### Surface points

`extract_occupied_points(sample_budget=2000, seed=0)` returns borrowed CUDA
buffers: `positions`, `count`, and `source_voxels`. Only the prefix below
`count[0]` is valid. The budget counts proposals; rejected proposals are not
refilled. Optional `instance_slot`, `semantic_filter`, and `voxel_selection`
filters intersect. `colors_uint8()`, `features()`, and `instance_state_uint16()`
gather corresponding attributes. Buffers are reused by subsequent queries, and
source indices are invalidated by block recycling or map reset.

### Static geometry

Enable `MapperCfg.enable_static` and call
`mapper.update_static_obstacles(scene)` with a `SceneData`. Its cuboids,
capsules, cylinders, meshes, and voxel grids populate a separate static SDF
channel combined with observed geometry by minimum signed distance.
`SceneData` and `StampObstacleData` borrow CUDA buffers; keep their owners and
mesh resources alive until stream work completes. See the
[mapper README](scenefields/mapper/__init__.py)
and [native runtime](cpp_runtime/mapper/README.md) for integration details.

## Scenes and datasets

```python
from scenefields.scene import load_config, validate_scene
from scenefields.data import Hdf5Dataset

config = validate_scene(load_config("configs/tabletop.yaml"))
dataset = Hdf5Dataset("data/tabletop", split="train", rig="front")
sample = dataset[0]
rgb = sample["rgb_left"]
depth = sample["depth_left"]
K = sample["calibration/K_left"]
camera_to_world = sample["calibration/T_world_from_left"]
```

Scene configurations use meters and resolve asset paths relative to the YAML
file. Poses accept a 4×4 transform or `xyz` and `quaternion_wxyz`; cameras also
accept `look_at` and optional `up`.

`Hdf5Dataset` returns NumPy arrays for RGB, depth, disparity, masks, annotations,
and calibration. `DatasetWriter` writes records; `write_split` partitions
physical scenes so views of the same scene remain in one split. Missing labels
and known-empty labels are distinct. Instance IDs within an image are separate
from physical scene identities.

`scenefields.robot.RobotGeometry` supplies cuRobo-backed geometry and optional
projected sphere priors. Use synchronized joint states and camera calibration.

See [data generation](scenefields/sdg/__init__.py), the
[example scene configuration](configs/tabletop.yaml), and
[training utilities](scenefields/neural/training/__init__.py).
