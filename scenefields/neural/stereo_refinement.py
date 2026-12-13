# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two disparity corrections with packed gates and subpixel mask contraction."""

import torch
from torch import nn
from torch.nn import functional as F

from .stereo_aggregation import ChannelMixer


def matching_tables(left, right, volume):
    """Flatten per-pixel geometry and epipolar correlation into sampling rows."""
    batch, channels, height, width = left.shape
    pixels = batch * height * width
    correlation = torch.einsum("bchw,bchv->bhwv", left, right) / channels
    geometry = volume.permute(0, 3, 4, 1, 2).reshape(pixels, 8, 1, 48)
    tables = [(geometry, correlation.reshape(pixels, 1, 1, width).to(left.dtype))]
    tables.append(tuple(F.avg_pool2d(table, (1, 2), stride=(1, 2)) for table in tables[0]))
    return tables


def lookup_neighborhood(tables, disparity, offsets):
    """Sample nine horizontal neighbors at each of two matching resolutions."""
    batch, _, height, width = disparity.shape
    center = disparity.reshape(-1, 1, 1, 1)
    columns = torch.arange(width, device=disparity.device, dtype=disparity.dtype)
    columns = columns.view(1, 1, width, 1).expand(batch, height, width, 1).reshape(-1, 1, 1, 1)
    neighbors = offsets.to(disparity)
    result = []
    for level, pair in enumerate(tables):
        positions = (center / (2**level), (columns - center) / (2**level))
        for table, position in zip(pair, positions, strict=True):
            coordinate = position + neighbors
            horizontal = 2 * coordinate / max(table.shape[-1] - 1, 1) - 1
            grid = torch.cat((horizontal, torch.zeros_like(horizontal)), dim=-1)
            # Bound the flattened sampling batch for CUDA grid-sampler backends.
            chunks = [(table, grid)]
            if table.shape[0] > 614400:
                chunks = list(zip(table.split(614400), grid.split(614400), strict=True))
            pieces = [
                F.grid_sample(
                    rows.contiguous(),
                    coordinates.contiguous(),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                for rows, coordinates in chunks
            ]
            sampled = torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
            result.append(sampled.reshape(batch, height, width, -1))
    return torch.cat(result, dim=-1).permute(0, 3, 1, 2).contiguous()


class PackedRecurrentCell(nn.Module):
    """A 64-channel recurrent state with packed update/reset parameters."""

    def __init__(self, kernel):
        super().__init__()
        self.gates = nn.Conv2d(192, 128, kernel, padding=kernel // 2)
        self.candidate = nn.Conv2d(192, 64, kernel, padding=kernel // 2)

    def forward(self, state, inputs, joint):
        # Keep the trained output width per convolution: changing it can change
        # reduced-precision accumulation even when the packed weights agree.
        update, reset = [
            F.conv2d(joint, weight, bias, padding=self.gates.padding).sigmoid()
            for weight, bias in zip(
                self.gates.weight.chunk(2), self.gates.bias.chunk(2), strict=True
            )
        ]
        proposal = self.candidate(torch.cat((reset * state, inputs), dim=1)).tanh()
        return (1 - update) * state + update * proposal


class DisparityUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry = nn.Sequential(
            nn.Conv2d(162, 128, 1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU()
        )
        self.displacement = nn.Sequential(
            nn.Conv2d(1, 32, 7, padding=3),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.motion_fusion = nn.Conv2d(160, 63, 1)
        self.input_mix = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())
        self.state_mix = nn.Sequential(nn.Conv2d(192, 192, 3, padding=1), nn.ReLU())
        self.cells = nn.ModuleList(PackedRecurrentCell(kernel) for kernel in (1, 3))
        self.delta = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            ChannelMixer(64),
            ChannelMixer(64),
            nn.Conv2d(64, 1, 3, padding=1),
        )
        self.mask = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
        )

    def forward(self, state, context, evidence, disparity, blend):
        evidence = self.geometry(evidence)
        offset = self.displacement(disparity)
        motion = F.relu(self.motion_fusion(torch.cat((evidence, offset), dim=1)))
        inputs = self.input_mix(torch.cat((context, motion, disparity), dim=1))
        joint = self.state_mix(torch.cat((inputs, state), dim=1))
        narrow = self.cells[0](state, inputs, joint)
        wide = self.cells[1](state, inputs, joint)
        state = narrow * blend + wide * (1 - blend)
        return state, self.delta(state), self.mask(state) * 0.25


class RefinementTail(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.ModuleDict(
            {name: nn.Conv2d(64, 64, 3, padding=1) for name in ("state", "input")}
        )
        self.channel_gate = nn.Sequential(
            nn.Conv2d(64, 4, 1, bias=False), nn.ReLU(), nn.Conv2d(4, 64, 1, bias=False)
        )
        self.spatial_gate = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.update = DisparityUpdate()
        self.image_down = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(16),
            nn.LeakyReLU(),
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm2d(16),
            nn.ReLU(),
        )
        self.mask_up = nn.Sequential(
            nn.ConvTranspose2d(16, 16, 4, stride=2, padding=1, bias=False), nn.LeakyReLU()
        )
        self.mask_fusion = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.LeakyReLU()
        )
        self.mask_logits = nn.ConvTranspose2d(32, 9, 4, stride=2, padding=1)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "offsets", torch.arange(-4, 5).float().view(1, 1, 9, 1), persistent=False
        )

    def forward(self, left_rgb, left, right, volume, initial):
        image = self.image_down(((left_rgb - self.mean) / self.std).contiguous())
        state = self.context["state"](left).tanh()
        context = F.relu(self.context["input"](left))
        pooled = (F.adaptive_avg_pool2d(context, 1), F.adaptive_max_pool2d(context, 1))
        context = (self.channel_gate(pooled[0]) + self.channel_gate(pooled[1])).sigmoid() * context
        spatial = torch.cat(
            (context.mean(dim=1, keepdim=True), context.max(dim=1, keepdim=True).values), dim=1
        )
        blend = self.spatial_gate(spatial).sigmoid()
        tables = matching_tables(left, right, volume)
        disparity = initial
        for _ in range(2):
            disparity = disparity.detach()
            evidence = lookup_neighborhood(tables, disparity, self.offsets)
            state, correction, detail = self.update(state, context, evidence, disparity, blend)
            disparity = disparity + correction
        detail = self.mask_up(detail)
        if detail.shape[-2:] != image.shape[-2:]:
            detail = F.interpolate(
                detail, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
        weights = self.mask_logits(self.mask_fusion(torch.cat((detail, image), dim=1))).softmax(
            dim=1
        )
        batch, _, height, width = disparity.shape
        neighbors = F.unfold(disparity * 4, kernel_size=3, padding=1).view(
            batch, 9, height, 1, width, 1
        )
        weights = weights.float().view(batch, 9, height, 4, width, 4)
        full = (neighbors * weights).sum(dim=1).reshape(batch, 1, height * 4, width * 4)
        return disparity, full
