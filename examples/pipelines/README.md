<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Perception-to-mapping pipeline

```bash
python -m pip install -e '.[neural]'
python examples/pipelines/infer_and_map.py --demo --device cuda
python examples/pipelines/infer_and_map.py --robot yam --left left.png --device cuda
python examples/pipelines/infer_and_map.py --left left.png --right right.png \
  --camera camera.json --device cuda --output inference/stereo
```

`--demo` uses a 64 × 96 patterned stereo plane to check input/output handling.
Add `--robot yam` for segmentation. The example leaves sphere priors unavailable;
use [SharedPredictor](../../API.md#perception) for joint stereo and
segmentation with one backbone pass.

For your images, supply a rectified stereo pair and effective calibration:

```json
{
  "K": [[350, 0, 335.5], [0, 350, 187.5], [0, 0, 1]],
  "baseline_m": 0.06,
  "T_world_from_camera_optical": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
}
```

Replace the example values with your calibration. Pose is required for mapping.
`--resize HEIGHT WIDTH` updates images and intrinsics together; dimensions must
be multiples of eight and at least 64.

For generated data, install `.[neural,train]` and replace `--left` with
`--dataset data/tabletop --split test --rig front --limit 1`.
Calibration and poses come from the dataset.

Mapping additionally requires the [mapper dependencies](../../scenefields/mapper/__init__.py):

```bash
python -m pip install -e '.[neural,train,mapper]'
python examples/pipelines/infer_and_map.py --dataset data/tabletop --rig front \
  --device cuda --map --map-center 0 0 0.8 --output inference/mapped
```

The example uses a 1.28 m TSDF cube with 2 cm voxels and a 5.12 m ESDF cube with
4 cm voxels. `--map-center X Y Z` places the workspace. Use
`--demo --device cuda --map --depth-source ground_truth` to check mapping with
analytic depth. `--robot yam --exclude-robot` excludes robot probabilities >=0.5.

Each observation writes predictions, RGB, and available depth/calibration to
NPZ plus a box-preview PNG. `summary.json` records detections and depth source.
Mapping also writes `blocks.pt` and ESDF/render outputs in `map.npz`.
See the [mapper guide](../../scenefields/mapper/__init__.py)
for the sequence examples and their external data requirements.
