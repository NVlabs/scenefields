<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Perception examples

[infer.py](infer.py) runs stereo depth, object detection and segmentation, and
robot detection and segmentation with one shared backbone pass. Supply
synchronized, rectified RGB images and select a robot head:

```bash
python examples/perception/infer.py --left left.png --right right.png --robot yam
```

The output is `inference/perception/predictions.npz`. It contains disparity,
boxes, masks, and the left RGB image. Add `--camera camera.json` for metric depth:

```json
{
  "K": [[350, 0, 335.5], [0, 350, 187.5], [0, 0, 1]],
  "baseline_m": 0.06
}
```

Replace these values with calibration matching your images. Use `--checkpoint`
for another checkpoint, `--device cpu` for CPU inference, and `--output` to
choose the NPZ file. This example supplies no robot sphere prior; see
[the perception API](../../API.md#perception) for prior-aware inference.

Inspect the saved output:

```bash
python examples/visualization/predictions.py --input inference/perception/predictions.npz
```
