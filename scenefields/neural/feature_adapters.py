# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RGB fusion adapters used by the shared perception model."""

import torch
from torch import nn


class ShallowRGBPyramid(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = tuple(channels)
        # A 2x2 stride-2 stem uses the same cell centers as FeatureBackbone.
        self.stem = nn.Sequential(nn.Conv2d(3, self.channels[0], 2, stride=2), nn.SiLU())
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.AvgPool2d(2, stride=2, ceil_mode=True),
                nn.Conv2d(a, a, 3, padding=1, groups=a),
                nn.SiLU(),
                nn.Conv2d(a, b, 1),
                nn.SiLU(),
            )
            for a, b in zip(self.channels[:-1], self.channels[1:], strict=True)
        )

    def forward(self, rgb):
        values = [self.stem(rgb)]
        for stage in self.stages:
            values.append(stage(values[-1]))
        return tuple(values)


class RGBMatchedFeatureAdapters(nn.Module):
    """Fuse matched RGB/feature widths with 399,200 trainable parameters.

    Hidden widths are capped at the feature width; only the concatenated
    input is wider. Outputs are signed projections for segmentation.
    """

    channels = (16, 64, 128, 192)
    levels = ("x2", "p4", "p8", "p16")
    rgb_channels = channels
    refinement_blocks = (2, 4, 4, 4)
    architecture = "stereo_rgb_fusion_c16_64_128_192_rgb16_64_128_192_dw2_4_4_4_v1"

    def __init__(self):
        super().__init__()
        self.rgb_pyramid = ShallowRGBPyramid(self.rgb_channels)
        self.fusion = nn.ModuleList()
        for c, r, depth in zip(self.channels, self.rgb_channels, self.refinement_blocks, strict=True):
            layers = [nn.Conv2d(c + r, c, 1), nn.SiLU()]
            for index in range(depth):
                layers.extend((
                    nn.Conv2d(c, c, 3, padding=1, groups=c),
                    nn.SiLU(),
                    nn.Conv2d(c, c, 1),
                ))
                if index + 1 < depth:
                    layers.append(nn.SiLU())
            self.fusion.append(nn.Sequential(*layers))

    def forward(self, features, rgb):
        if len(features) != len(self.fusion):
            raise ValueError("Expected x2, P4, P8 and P16 features")
        appearances = self.rgb_pyramid(rgb)
        output = []
        for layer, value, appearance in zip(self.fusion, features, appearances, strict=True):
            if value.shape[0] != appearance.shape[0] or value.shape[-2:] != appearance.shape[-2:]:
                raise ValueError("RGB and stereo feature grids must match, including stereo padding")
            output.append(layer(torch.cat((value, appearance.to(value.dtype)), dim=1)))
        return tuple(output)
