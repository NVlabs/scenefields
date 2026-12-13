# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SceneFields ROI projections and P4/P8/P2 mask decoding."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ModelConfig


def roi_grid(boxes: Tensor, size: int) -> Tensor:
    """Pixel-center sampling, with unclipped image-normalized coordinates."""
    t = (torch.arange(size, device=boxes.device, dtype=torch.float32) + 0.5) / size
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    x = boxes[..., 0, None, None] + xx * (boxes[..., 2] - boxes[..., 0])[..., None, None]
    y = boxes[..., 1, None, None] + yy * (boxes[..., 3] - boxes[..., 1])[..., None, None]
    return torch.stack((2 * x - 1, 2 * y - 1), -1)


def sample_rois(feature: Tensor, boxes: Tensor, size: int, mode: str = "bilinear") -> Tensor:
    """Pack K grids vertically; never replicate B full feature maps K times."""
    b, k = boxes.shape[:2]
    grid = roi_grid(boxes.detach().float(), size).reshape(b, k * size, size, 2)
    # Keep coordinates in FP32: BF16 quantization is several image pixels near
    # the edge of a WVGA crop and would erase the detail this stage must retain.
    sampled = F.grid_sample(
        feature.float(), grid, mode=mode, padding_mode="zeros", align_corners=False
    )
    return sampled.reshape(b, feature.shape[1], k, size, size).permute(0, 2, 1, 3, 4)


def complete_square_crop(boxes: Tensor, expansion: float, hw: tuple[int, int]) -> Tensor:
    scale = boxes.new_tensor((hw[1], hw[0], hw[1], hw[0]))
    pixels = boxes.detach().float() * scale
    center = (pixels[..., :2] + pixels[..., 2:]) * 0.5
    side = (pixels[..., 2:] - pixels[..., :2]).amax(-1).clamp_min(1.0) * expansion
    return torch.cat((center - side[..., None] / 2, center + side[..., None] / 2), -1) / scale


class Projection(nn.Sequential):
    def __init__(self, cin: int, cout: int, roi: bool = False):
        super().__init__(
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.GroupNorm(8, cout) if roi else nn.BatchNorm2d(cout),
            nn.SiLU(),
        )


class ROIResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x + self.norm(self.pw(self.dw(x))))


class SharedP4P2MaskDecoder(nn.Module):
    def __init__(self, config: ModelConfig, *, objects: bool = False):
        super().__init__()
        self.config = config
        self.task_embedding = nn.Parameter(torch.zeros(8))
        self.detail_size = config.detail_sizes[0 if objects else 1]
        self.crop_expansion = config.crop_expansions[0 if objects else 1]
        self.objects = objects
        condition_channels = 9 if objects else 11
        self.coarse_projection = Projection(
            config.width + condition_channels, config.mask_width, roi=True
        )
        self.coarse_blocks = nn.Sequential(*(ROIResidualBlock(config.mask_width) for _ in range(2)))
        self.coarse_logits = nn.Conv2d(config.mask_width, 1, 1)
        self.detail_projection = Projection(64, config.detail_width, roi=True)
        self.detail_fusion = Projection(
            config.mask_width + config.detail_width + 1 + condition_channels,
            config.mask_width,
            roi=True,
        )
        self.detail_blocks = nn.Sequential(*(ROIResidualBlock(config.mask_width) for _ in range(2)))
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(config.mask_width, 32, 2, stride=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.residual_logits = nn.Conv2d(32, 1, 1)
        self.p8_projection = nn.Conv2d(128, config.width, 1, bias=False)
        nn.init.zeros_(self.p8_projection.weight)

    def sample_coarse(self, p4, crops, size, p8=None):
        if p8 is None:
            raise ValueError("P8 mask features are required")
        base = sample_rois(p4, crops, size).flatten(0, 1)
        context = self.p8_projection(sample_rois(p8, crops, 7).flatten(0, 1))
        return base + F.interpolate(context, (size, size), mode="bilinear", align_corners=False)

    def condition(self, boxes, crops, prompts, available, size):
        b, k = boxes.shape[:2]
        grid = (roi_grid(crops, size) + 1) * 0.5
        occupancy = (
            (grid[..., 0] >= boxes[..., 0, None, None])
            & (grid[..., 0] <= boxes[..., 2, None, None])
            & (grid[..., 1] >= boxes[..., 1, None, None])
            & (grid[..., 1] <= boxes[..., 3, None, None])
        ).float()[:, :, None]
        embed = self.task_embedding[None, None, :, None, None].expand(b, k, -1, size, size)
        if self.objects:
            return torch.cat((occupancy, embed), 2).flatten(0, 1)
        spheres = sample_rois(prompts.float(), crops, size)
        flags = available[:, None, :, None, None].expand(-1, k, -1, size, size)
        return torch.cat((occupancy, spheres, flags.float(), embed), 2).flatten(0, 1)

    def forward(
        self,
        p4: Tensor,
        p2: Tensor,
        boxes: Tensor,
        prompts: Tensor,
        available: Tensor,
        image_hw: tuple[int, int] | None = None,
        crop_boxes: Tensor | None = None,
        p8: Tensor | None = None,
    ) -> dict:
        b, k = boxes.shape[:2]
        r = self.config.coarse_size
        s = self.detail_size
        crops = complete_square_crop(
            boxes if crop_boxes is None else crop_boxes,
            self.crop_expansion,
            image_hw or self.config.input_hw,
        )
        coarse_input = torch.cat(
            (
                self.sample_coarse(p4, crops, r, p8),
                self.condition(boxes, crops, prompts, available, r),
            ),
            1,
        )
        coarse_features = self.coarse_blocks(self.coarse_projection(coarse_input))
        coarse = self.coarse_logits(coarse_features).float()
        detail = self.detail_projection(sample_rois(p2, crops, s).flatten(0, 1))
        fused = torch.cat(
            (
                F.interpolate(coarse_features, size=(s, s), mode="bilinear", align_corners=False),
                F.interpolate(coarse, size=(s, s), mode="bilinear", align_corners=False),
                detail,
                self.condition(boxes, crops, prompts, available, s),
            ),
            1,
        )
        residual = self.residual_logits(
            self.upsample(self.detail_blocks(self.detail_fusion(fused)))
        ).float()
        final = (
            F.interpolate(coarse, size=(2 * s, 2 * s), mode="bilinear", align_corners=False)
            + residual
        )
        return {
            "logits": final.reshape(b, k, 2 * s, 2 * s),
            "coarse": coarse.reshape(b, k, r, r),
            "crops": crops,
        }
