<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# SceneFields

[Project Page](https://research.nvidia.com/labs/lpr/scenefields) |
[Model Weights](https://huggingface.co/nvidia/scenefields) |
[API](API.md)

SceneFields turns stereo RGB images into a persistent 3D scene representation,
with perception and GPU volumetric mapping in one repository. A shared model
predicts stereo disparity, object boxes and instance masks, and robot boxes and
masks. With camera calibration and poses, these observations feed TSDF fusion
to reconstruct the scene over time.

```mermaid
flowchart LR
    A[Rectified stereo RGB] --> B[Shared perception model]
    B --> C[Disparity / depth]
    B --> D[Object and robot boxes / masks]
    C --> E[TSDF fusion]
    D --> E
    F[Camera calibration and poses] --> E
    E --> G[ESDF and distance queries]
    E --> H[Meshes and point clouds]
    E --> I[Rendered depth, color, and normals]
    E --> J[Mapped instance information]
```

The repository also includes synthetic data generation, training utilities,
and Python and C++/CUDA runtimes for perception and mapping.

## Download model weights

Download the checkpoint from [Hugging Face](https://huggingface.co/nvidia/scenefields):

```bash
python download_checkpoint.py
```

The download requires no authentication and installs the checkpoint at
`scenefields/neural/checkpoints/scenefields-model.pt`.

## Run perception on your images

```python
from PIL import Image
from scenefields.neural import SharedPredictor

predict = SharedPredictor(robot="yam", device="cuda")
result = predict(
    Image.open("left.png").convert("RGB"),
    Image.open("right.png").convert("RGB"),
)
disparity = result["disparity"]
robot_mask = result["mask_probabilities"]["robot"]
```

Use rectified stereo pairs. Metric depth additionally requires camera intrinsics
and a stereo baseline matching the images. See [API.md](API.md) for inputs,
outputs, robot priors, and TensorRT export.

## Examples and guides

| Workflow | Guide |
| --- | --- |
| Stereo depth, object and robot detection and segmentation | [Perception](examples/perception/README.md) |
| RGB-D, feature, and LiDAR mapping | [Mapping](examples/mapping/README.md) |
| Model predictions to a TSDF map | [Pipeline](examples/pipelines/README.md) |
| View saved predictions and point clouds | [Visualization](examples/visualization/README.md) |
| Synthetic data generation | [SDG](scenefields/sdg/__init__.py) |
| Dataset adapters, losses, and validation | [Training utilities](scenefields/neural/training/__init__.py) |
| Native CUDA-buffer integration | [C++ perception](cpp_runtime/neural/README.md) · [C++ mapper](cpp_runtime/mapper/README.md) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution and DCO sign-off guidance.

## License

SceneFields is released under the [Apache 2.0 license](LICENSE).

The separately downloaded shared-model checkpoint is provided under the
[NVIDIA Open Model License](https://www.nvidia.com/content/dam/en-zz/Solutions/license-agreements/enterprise-software/nvidia-open-model-license-agreements-24-10-2025.pdf).
See the [model card](https://huggingface.co/nvidia/scenefields) for model details.
Bundled example assets carry SPDX license headers in their source files.

## Third-Party Software

Research and architecture acknowledgements are listed in [NOTICE](NOTICE).

This project downloads and installs additional third-party open source software
through its dependencies and optional extras. Review the license terms of those
projects before use. External datasets, robot assets, and model weights retrieved
by examples or data-generation workflows are governed by their respective terms
and licenses.

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**
