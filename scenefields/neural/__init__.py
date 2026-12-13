# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared stereo depth, object detection and segmentation, and robot perception.

One backbone serves all tasks. The checkpoint contains nine robot heads;
loading selects one. Optional neural dependencies load on demand.

Example::

    from scenefields.neural import SharedPredictor

    predict = SharedPredictor(robot="yam", device="cuda")
    result = predict(left_rgb, right_rgb)
    disparity = result["disparity"]
    robot_mask = result["mask_probabilities"]["robot"]

StereoPredictor and SegmentationPredictor expose individual tasks from the
same checkpoint. Camera calibration is required to convert disparity to metric
depth. Download weights from the repository root with::

    python download_checkpoint.py

See API.md for input/output contracts, robot sphere priors, and TensorRT export,
and examples/perception/README.md for the runnable stereo example.
"""

from importlib import import_module

_EXPORTS = {
    "ModelConfig": ("config", "ModelConfig"),
    "SharedModel": ("shared", "SharedModel"),
    "SegmentationPredictor": ("inference", "SegmentationPredictor"),
    "StereoPredictor": ("stereo_inference", "StereoPredictor"),
    "load_shared_checkpoint": ("checkpoint", "load_shared_checkpoint"),
    "SharedPredictor": ("inference", "SharedPredictor"),
    "default_checkpoint": ("checkpoint", "default_checkpoint"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), symbol)
    globals()[name] = value
    return value
