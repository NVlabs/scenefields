# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from torch import nn

from .stereo_aggregation import StereoPyramidFilter


class InitialStereo(nn.Module):
    """Trained 48-bin group-correlation estimator and recurrent geometry volume."""

    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Conv2d(a, b, 1) for a, b in ((64, 64), (128, 128), (192, 192))
        )
        self.p4_matching = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, padding_mode="replicate", bias=False),
            nn.BatchNorm2d(64),
        )
        self.filter = StereoPyramidFilter()

    def forward(self, left, right):
        left = [p(x) for p, x in zip(self.projections, left)]
        right = [p(x) for p, x in zip(self.projections, right)]
        # Shared BN statistics across the two rectified views.
        p4 = self.p4_matching(torch.cat((left[0], right[0]), dim=0))
        left[0], right[0] = p4.chunk(2, dim=0)
        # G8 group correlation, averaged over groups for the initial aggregator
        # and retained per group for recurrent refinement.
        left_p4, right_p4 = left[0], right[0]
        volume = []
        groups = []

        def correlate(a, b):
            product = a * b
            grouped = product.reshape(
                product.shape[0], 8, 8, product.shape[2], product.shape[3]
            ).mean(2)
            return grouped.mean(1), grouped

        for d in range(48):
            if d:
                corr, grouped = correlate(left_p4[:, :, :, d:], right_p4[:, :, :, :-d])
                corr = F.pad(corr, (d, 0))
                grouped = F.pad(grouped, (d, 0))
            else:
                corr, grouped = correlate(left_p4, right_p4)
            volume.append(corr)
            groups.append(grouped)
        cost = torch.stack(volume, dim=1)
        logits = self.filter(cost, left)
        probability = logits.float().softmax(1)
        bins = torch.arange(48, device=probability.device, dtype=torch.float32)[None, :, None, None]
        # Full-resolution pixel units, while retaining the native P4 grid.
        initial = (probability * bins).sum(1, keepdim=True) * 4
        return initial, left_p4, right_p4, torch.stack(groups, dim=2)
