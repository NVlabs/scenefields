<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# C++/CUDA perception runtime

The runtime provides TensorRT execution, image/mask postprocessing, temporal
state, tracking, and cross-camera association. It accepts caller-owned CUDA
buffers and streams. Camera capture and robot control belong to the application.

## Build and install

Run from the repository root with CUDA, C++17, and TensorRT installed:

```bash
cmake -S cpp_runtime/neural -B build/neural \
  -DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCMAKE_CUDA_ARCHITECTURES=native \
  -DSCENEFIELDS_NEURAL_TENSORRT=ON
cmake --build build/neural -j4
cmake --install build/neural --prefix /path/to/install
```

Without `SCENEFIELDS_NEURAL_TENSORRT`, the build includes CUDA postprocessing
and tracking only. Set `TENSORRT_INCLUDE_DIR` and `TENSORRT_LIBRARY` explicitly
when needed.

Consumers use `find_package(SceneFieldsNeuralRuntime CONFIG REQUIRED)` and link
`SceneFields::neural_runtime` or `SceneFields::neural_engine`.

## Shared model bundle

Export engines on the target GPU with the matching TensorRT version using the
[perception guide](../../API.md#tensorrt-export). The bundled
`libscenefields_perception.so` supplies fused stereo and detector kernels and is
loaded automatically before engine deserialization.

Include `neural_perception/shared_bundle.h` and construct
`scenefields::neural::SharedBundle(directory, batch, prior_mode)`. The
`scenefields-model-bundle-v1` contract fixes 1280 × 720 inputs and supports
batches one and two. Each mode uses a joint stereo/segmentation core followed
by ROI-mask decoding:

| `RobotPriorMode` | Robot ROI | Use |
| --- | --- | --- |
| `WithoutPrior` | Learned image-only detector | Initial calibration |
| `WithPrior` | Projected sphere bounds | Calibration refinement and pick/place |

Bind RGB, the prior when required, disparity, P2/P4/P8 features, detections,
selected boxes, and mask outputs. Enqueue the core, select the top 24 valid
object centers, then enqueue masks on the same stream. Keep buffers and engines
alive until execution completes. The with-prior core omits robot detection.

Robot masks use 256 × 256 ROIs (`runtime::kRobotMaskRoiSize`). Object masks use
56 × 56 ROIs; tracking upsamples them to its 112 × 112 consumer layout
(`runtime::kMaskRoiSize`). `SharedBundle` checks binding shapes and types.

## Tests

Configure with `-DSCENEFIELDS_NEURAL_BUILD_TESTS=ON` to build runtime tests:

```bash
build/neural/neural_perception_multiview_gates
build/neural/scenefields_neural_engine_smoke /path/to/core.engine
```

The engine smoke test requires FP32 I/O and checks binding rejection,
independent buffers, and finite outputs. Evaluate perception quality separately
on representative inputs.
