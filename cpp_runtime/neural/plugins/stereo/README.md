<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Stereo TensorRT plugins

The shared perception export uses these kernels through
`libscenefields_perception.so`. Build and export with the
[perception plugin instructions](../segmentation/README.md).

| Plugin | Operation |
| --- | --- |
| `SceneFieldsStereoDirectLayoutsC64` | Constructs initial cost and group-geometry layouts directly from left/right features. |
| `SceneFieldsStereoGeometryLookupTiled` | Samples geometry and horizontal-correlation levels into NCHW features. |

The tensor contract uses 64 matching channels, eight groups, and 48 disparity
bins. Storage supports FP16 and FP32; coordinates, interpolation, and reductions
use FP32. FP16 products and group means round before downstream reductions.
The build uses `--fmad=false` to preserve the tested arithmetic order.

For a consumer that needs only stereo plugins, build the standalone library:

```bash
cmake -S cpp_runtime/neural/plugins/stereo -B build/stereo_plugins \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/stereo_plugins -j4
```

Pass its path explicitly when building or loading standalone engines. Use one
plugin library per process to avoid registering the stereo creators twice.
