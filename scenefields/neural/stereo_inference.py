# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stereo disparity and calibrated depth without segmentation or a robot selection."""

import math

import torch

from ._image import image_tensor
from .checkpoint import load_shared_checkpoint


class StereoPredictor:
    def __init__(self, checkpoint=None, *, model=None, device="cpu"):
        if checkpoint is not None and model is not None:
            raise ValueError("Supply a stereo checkpoint or model, not both")
        self.model = (
            load_shared_checkpoint(checkpoint, robot="yam", device=device)[0].stereo
            if model is None
            else model.to(device).eval()
        )
        self.device = device

    @torch.inference_mode()
    def __call__(self, left, right, *, calibration=None):
        result = self.model(image_tensor(left, self.device), image_tensor(right, self.device))
        if calibration is not None:
            result.update(calibrated_depth(result["disparity"], calibration, self.device))
        return result


def calibrated_depth(disparity, calibration, device):
    k = torch.as_tensor(calibration["K"], device=device, dtype=torch.float32)
    baseline = float(calibration["baseline_m"])
    if (
        not math.isfinite(baseline)
        or baseline <= 0
        or k.shape != (3, 3)
        or not torch.isfinite(k).all()
        or k[0, 0] <= 0
    ):
        raise ValueError("Depth needs a positive finite baseline and valid K")
    good = torch.isfinite(disparity) & (disparity > 0)
    return dict(
        depth_valid=good,
        depth_m=torch.where(
            good, k[0, 0] * baseline / disparity, torch.full_like(disparity, float("nan"))
        ),
    )
