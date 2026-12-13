# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P4-center detection from independently projected P4/P8/P16 features."""

import torch
from torch import nn
from torch.nn import functional as F

from .heads import Projection


class CenterHead(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.laterals = nn.ModuleDict(
            {name: nn.Conv2d(64, width, 1) for name in ("p4", "p8", "p16")}
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU()
        )
        self.heat = nn.Conv2d(width, 1, 1)
        self.offset = nn.Conv2d(width, 2, 1)
        self.size = nn.Conv2d(width, 2, 1)

    def forward(self, features):
        value = self.laterals["p4"](features["p4"])
        for name in ("p8", "p16"):
            value = value + F.interpolate(
                self.laterals[name](features[name]),
                size=value.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        value = self.fuse(value)
        return self.heat(value), self.offset(value), self.size(value)


class CenterDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_adapters = nn.ModuleDict(
            {
                name: Projection(channels, config.width)
                for name, channels in zip(config.levels, config.channels, strict=True)
            }
        )
        self.detector = CenterHead()

    def forward(self, pyramid):
        return self.detector(
            {
                name: projection(value)
                for (name, projection), value in zip(
                    self.image_adapters.items(), pyramid, strict=True
                )
            }
        )


def decode_centers(logits, offsets, sizes, hw):
    """Preserve 3x3 heat peaks and decode dense normalized boxes, without IoU NMS."""
    heat = logits.float().sigmoid()
    peaks = heat == F.max_pool2d(heat, 3, stride=1, padding=1)
    quality = torch.where(peaks, logits.float(), logits.new_tensor(-100.0, dtype=torch.float32))
    height, width = logits.shape[-2:]
    y = torch.arange(height, device=logits.device, dtype=torch.float32)
    x = torch.arange(width, device=logits.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    centers = offsets.float() + torch.stack((xx, yy))[None]
    half = sizes.float().clamp_min(0) / 2
    boxes = torch.cat((centers - half, centers + half), 1).permute(0, 2, 3, 1) * 4
    boxes = (boxes / boxes.new_tensor([hw[1], hw[0], hw[1], hw[0]])).clamp(0, 1)
    return quality.flatten(2).transpose(1, 2), boxes.flatten(1, 2)
