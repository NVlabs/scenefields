<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Visualization examples

```bash
python -m pip install -e '.[examples]'
python examples/visualization/rgbd.py --demo
# Stop the first viewer before starting another on the same port.
python examples/visualization/predictions.py --demo
```

Open `http://127.0.0.1:8080`. Use `--port` for another port, `--seconds 2` for a
short server check, and Ctrl-C to stop. These synthetic demos check visualization.

To view an NPZ saved by the perception or pipeline example:

```bash
python examples/visualization/predictions.py --input inference/example/demo.npz
python examples/visualization/rgbd.py --input inference/example/demo.npz --stride 2
```

Masks appear green for objects and red for the robot; valid object boxes appear
yellow. The RGB-D viewer needs metric depth and intrinsics. It also accepts
`rgb_left` (`uint8[H,W,3]`), `depth` (`[H,W]` meters), `K` (`[3,3]`), and optional
`T` (`[4,4]` camera-to-world) and `depth_valid` arrays. Without `T`, points use the
optical frame: x right, y down, z forward. Invalid and out-of-range depth is excluded.
