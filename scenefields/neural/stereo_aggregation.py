# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed three-scale filtering of SceneFields' 48-channel stereo cost grid."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelMixer(nn.Module):
    """Spatially filter a channel subset, then apply a residual channel MLP."""

    def __init__(self, channels):
        super().__init__()
        self.filtered_channels = channels // 4
        self.spatial = nn.Conv2d(
            self.filtered_channels, self.filtered_channels, 3, padding=1, bias=False
        )
        self.expand = nn.Conv2d(channels, channels * 4, 1, bias=False)
        self.normalization = nn.BatchNorm2d(channels * 4)
        self.contract = nn.Conv2d(channels * 4, channels, 1, bias=False)

    def forward(self, image):
        filtered, bypass = image.split(
            (self.filtered_channels, image.shape[1] - self.filtered_channels), dim=1
        )
        features = torch.cat((self.spatial(filtered), bypass), dim=1)
        features = self.normalization(self.expand(features))
        return image + self.contract(F.gelu(features))


class PyramidUnit(nn.Module):
    def __init__(self, channels, output_channels=None):
        super().__init__()
        if output_channels is None:
            self.reduction = nn.Identity()
            output_channels = channels
        else:
            self.reduction = nn.Sequential(
                nn.Conv2d(channels, output_channels, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
            )
        self.mixer = ChannelMixer(output_channels)

    def forward(self, image):
        return self.mixer(self.reduction(image))


class ImageCostGate(nn.Module):
    """Condition a cost level on separable, multi-scale image features."""

    def __init__(self, cost_channels, image_channels):
        super().__init__()
        self.projection = nn.Conv2d(image_channels, cost_channels, 1)
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    cost_channels,
                    cost_channels,
                    (1, width),
                    padding=(0, width // 2),
                    groups=cost_channels,
                ),
                nn.Conv2d(
                    cost_channels,
                    cost_channels,
                    (width, 1),
                    padding=(width // 2, 0),
                    groups=cost_channels,
                ),
            )
            for width in (7, 11, 21)
        )
        self.merge = nn.Conv2d(cost_channels, cost_channels, 1)

    def forward(self, cost, image):
        base = self.projection(image)
        evidence = base
        for branch in self.branches:
            evidence = evidence + branch(base)
        return self.merge(evidence) * cost


class StereoPyramidFilter(nn.Module):
    """Encode P4/P8/P16 costs and recover a P4 disparity-logit grid."""

    def __init__(self):
        super().__init__()
        widths = (48, 96, 192)
        self.encoders = nn.ModuleList(
            nn.Sequential(*(PyramidUnit(width) for _ in range(count)))
            for width, count in zip(widths, (4, 7, 15), strict=True)
        )
        self.downsamples = nn.ModuleList(
            PyramidUnit(widths[level], widths[level + 1]) for level in range(2)
        )
        self.feature_gates = nn.ModuleList(
            ImageCostGate(cost, image) for cost, image in zip(widths, (64, 128, 192), strict=True)
        )
        self.skip_mixers = nn.ModuleList(PyramidUnit(width) for width in widths[:2])
        self.decoders = nn.ModuleList(
            nn.Sequential(
                nn.ConvTranspose2d(
                    source, target, 3, stride=2, padding=1, output_padding=1, bias=False
                ),
                nn.BatchNorm2d(target),
            )
            for source, target in ((192, 96), (96, 48))
        )

    def forward(self, cost, images):
        encoded = []
        for level, (encoder, gate) in enumerate(
            zip(self.encoders, self.feature_gates, strict=True)
        ):
            if level:
                cost = self.downsamples[level - 1](cost)
            cost = gate(encoder(cost), images[level])
            encoded.append(cost)
        for decoder, level in zip(self.decoders, (1, 0), strict=True):
            cost = F.relu(decoder(cost) + self.skip_mixers[level](encoded[level]))
        return cost
