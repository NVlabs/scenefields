<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Examples

Run commands from the repository root. Choose a subsystem or connect perception
and mapping with the pipeline example.

| Category | Purpose | Examples |
| --- | --- | --- |
| Perception | Stereo depth, object/robot boxes, and masks | [Perception](perception/README.md) |
| Mapping | RGB-D, learned features, and LiDAR integration | [Mapping](mapping/README.md) |
| Pipelines | Inference followed by optional TSDF fusion | [Perception to mapping](pipelines/README.md) |
| Visualization | Inspect saved predictions and RGB-D point clouds | [Visualization](visualization/README.md) |

Download the SceneFields model before running perception:

```bash
python download_checkpoint.py
```

Mapping examples consume depth or LiDAR independently of the SceneFields model.
The feature examples use a separate C-RADIO model. Visualization reads saved
outputs without running inference.

Small robot assets are under [assets/](assets/).
See [API.md](../API.md) for the basic Python APIs.
