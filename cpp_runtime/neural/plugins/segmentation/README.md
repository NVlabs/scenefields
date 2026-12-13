<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# SceneFields perception TensorRT plugins

`libscenefields_perception.so` registers the [stereo plugins](../stereo/README.md),
`SceneFieldsCenterDecode` and `SceneFieldsPackedROISample`. All are first-party
SceneFields implementations. One library serves the shared model.

## Build and export

```bash
cmake -S cpp_runtime/neural/plugins/segmentation -B build/perception_plugins \
  -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release
cmake --build build/perception_plugins -j4
python -m scenefields.neural.shared_export --robot yam --batches 1 \
  --plugin-library build/perception_plugins/libscenefields_perception.so \
  --output /target/scenefields-model
```

Stereo layout/lookup fusion, FP16 neural compute, FP32 sensitive arithmetic,
and optimization level 2 are defaults. Add `--head-fusion` to use the optional
center decode and packed ROI plugins. Benchmark on the deployment target before
selecting them: the measured RTX 5090 full-model gain was below 1%.

## Tensor contracts

`SceneFieldsCenterDecode` takes heat `[B,1,H,W]`, offsets `[B,2,H,W]` and sizes
`[B,2,H,W]`, with the same FP16 or FP32 dtype. It preserves 3 × 3 sigmoid-space
local maxima and emits FP32 quality logits `[B,H*W,1]` and clipped normalized
boxes `[B,H*W,4]`. Centers and sizes are in stride-four feature-grid units.
Overlapping boxes are retained. Candidate ranking happens in native CUDA.

`SceneFieldsPackedROISample` takes features `[B,C,H,W]` and FP32 image-normalized
boxes `[B,K,4]`, returning FP32 `[B,K,C,R,R]`. Sampling uses pixel centers,
bilinear interpolation, zero padding and `align_corners=False`. Geometry stays
FP32, including when features are FP16.

## Checks

```bash
NEURAL_PERCEPTION_TEST_TRT=1 \
NEURAL_PERCEPTION_PLUGIN_LIBRARY="$PWD/build/perception_plugins/libscenefields_perception.so" \
  python -m pytest -q tests/neural/test_segmentation_plugins.py tests/neural/test_stereo_plugins.py
python -m pytest -q tests/neural/test_onnx_centernet.py
```

These checks cover numeric integration. Evaluate task quality using the target
GPU, precision, resolution, checkpoint and application inputs.
