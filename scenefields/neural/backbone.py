# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SceneFields-owned 2.813M RGB feature backbone for object/robot segmentation.

State names preserve the trained inference tensors.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURE = (
    "rgb_c16_64_128_192_x32c192_native_k7d2_pooled_tf2h6d32_cap22x39_"
    "convexp2_mlpexp2_fpn_c64_128_192_p2c32_k7d2_cradio64_v1"
)


def normalize(value):
    return F.normalize(value.float(), dim=1, eps=1e-6)


def upsample(value, reference):
    return F.interpolate(value, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class ConvNeXtBNReLU(nn.Module):
    def __init__(self, channels, expansion=2, kernel_size=7):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size, padding=kernel_size // 2, groups=channels
        )
        self.norm = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, channels * expansion, 1)
        self.project = nn.Conv2d(channels * expansion, channels, 1)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))

    def forward(self, value):
        hidden = self.norm(self.depthwise(value))
        hidden = self.project(F.relu(self.expand(hidden)))
        if getattr(self, "stable_fp16", False):
            return value.to(hidden.dtype) + self.gamma.to(hidden.dtype).view(1, -1, 1, 1) * hidden
        return value + self.gamma.view(1, -1, 1, 1) * hidden


def refinement(channels, depth):
    return nn.Sequential(*(ConvNeXtBNReLU(channels) for _ in range(depth)))


class CellCenteredDownsampleBNReLU(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(inputs, outputs, 2, stride=2), nn.BatchNorm2d(outputs), nn.ReLU()
        )

    def forward(self, value):
        height, width = value.shape[-2:]
        if int(height) % 2 or int(width) % 2:
            value = F.pad(value, (0, int(width) % 2, 0, int(height) % 2), mode="replicate")
        return self.project(value)


class TokenLayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, value):
        if getattr(self, "stable_fp16", False):
            dtype = value.dtype
            with torch.autocast(device_type=value.device.type, enabled=False):
                normalized = F.layer_norm(
                    value.float().permute(0, 2, 3, 1),
                    (self.weight.numel(),),
                    self.weight.float(),
                    self.bias.float(),
                    self.eps,
                )
            return normalized.permute(0, 3, 1, 2).to(dtype)
        mean = value.mean(dim=1, keepdim=True)
        variance = (value - mean).square().mean(dim=1, keepdim=True)
        normalized = (value - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class FullAttention2d(nn.Module):
    def __init__(self, channels=192, heads=6, head_dim=32, reference_token_count=300):
        super().__init__()
        assert channels == heads * head_dim
        self.channels, self.heads, self.head_dim = channels, heads, head_dim
        self.reference_token_count = reference_token_count
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.logit_scale = nn.Parameter(torch.full((heads,), math.log(math.sqrt(head_dim))))

    def forward(self, value):
        batch, _, height, width = value.shape
        count = int(height) * int(width)
        qkv = self.qkv(value).reshape(batch, 3, self.heads, self.head_dim, count)
        query, key, projected = qkv.unbind(dim=1)
        dtype = query.dtype
        if getattr(self, "stable_fp16", False):
            query = F.normalize(query.float(), dim=2, eps=1e-6).to(dtype).transpose(-1, -2)
            key = F.normalize(key.float(), dim=2, eps=1e-6).to(dtype).transpose(-1, -2)
        else:
            query = F.normalize(query, dim=2, eps=1e-6).transpose(-1, -2)
            key = F.normalize(key, dim=2, eps=1e-6).transpose(-1, -2)
        projected = projected.transpose(-1, -2)
        resolution_scale = math.log(float(count)) / math.log(float(self.reference_token_count))
        scale = (self.logit_scale.exp().clamp(max=100.0) * resolution_scale).view(
            1, self.heads, 1, 1
        )
        if getattr(self, "stable_fp16", False):
            scale = scale.to(dtype)
        attended = F.scaled_dot_product_attention(
            query * scale, key, projected, dropout_p=0.0, is_causal=False, scale=1.0
        )
        return self.project(attended.transpose(-1, -2).reshape(batch, self.channels, height, width))


class SpatialMLP(nn.Module):
    def __init__(self, channels=192, ratio=2):
        super().__init__()
        hidden = channels * ratio
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.contract = nn.Conv2d(hidden, channels, 1)

    def forward(self, value):
        return self.contract(self.depthwise(F.gelu(self.expand(value))))


class TransformerBlock192(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_attention = TokenLayerNorm2d(192)
        self.attention = FullAttention2d()
        self.attention_scale = nn.Parameter(torch.full((192,), 1e-5))
        self.norm_mlp = TokenLayerNorm2d(192)
        self.mlp = SpatialMLP()
        self.mlp_scale = nn.Parameter(torch.full((192,), 1e-5))

    def forward(self, value):
        if getattr(self, "stable_fp16", False):
            hidden = self.attention(self.norm_attention(value))
            value = (
                value.to(hidden.dtype)
                + self.attention_scale.to(hidden.dtype).view(1, -1, 1, 1) * hidden
            )
            hidden = self.mlp(self.norm_mlp(value))
            return (
                value.to(hidden.dtype) + self.mlp_scale.to(hidden.dtype).view(1, -1, 1, 1) * hidden
            )
        value = value + self.attention_scale.view(1, -1, 1, 1) * self.attention(
            self.norm_attention(value)
        )
        return value + self.mlp_scale.view(1, -1, 1, 1) * self.mlp(self.norm_mlp(value))


class FeatureBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.x2_stem = nn.Sequential(
            nn.Conv2d(3, 16, 2, stride=2), nn.BatchNorm2d(16), nn.ReLU(), ConvNeXtBNReLU(16)
        )
        self.x4_downsample = CellCenteredDownsampleBNReLU(16, 64)
        self.x4_blocks = refinement(64, 4)
        self.x8_downsample = CellCenteredDownsampleBNReLU(64, 128)
        self.x8_blocks = refinement(128, 4)
        self.x16_downsample = CellCenteredDownsampleBNReLU(128, 192)
        self.x16_blocks = refinement(192, 4)
        self.x32_patch_embed = nn.Conv2d(192, 192, 2, stride=2)
        self.x32_cpe = nn.Conv2d(192, 192, 3, padding=1, groups=192)
        self.x32_local = refinement(192, 2)
        self.x32_global = nn.Sequential(TransformerBlock192(), TransformerBlock192())
        self.lateral_x16 = nn.Conv2d(192, 192, 1)
        self.refine_x16 = refinement(192, 2)
        self.topdown_x16_to_x8 = nn.Conv2d(192, 128, 1)
        self.lateral_x8 = nn.Conv2d(128, 128, 1)
        self.refine_x8 = refinement(128, 2)
        self.topdown_x8_to_x4 = nn.Conv2d(128, 64, 1)
        self.lateral_x4 = nn.Conv2d(64, 64, 1)
        self.refine_x4 = refinement(64, 2)

    def _forward_x32(self, encoder_x16):
        embedded = self.x32_patch_embed(encoder_x16)
        local = self.x32_local(embedded + self.x32_cpe(embedded))
        hw = (min(int(local.shape[-2]), 22), min(int(local.shape[-1]), 39))
        pooled = local if tuple(local.shape[-2:]) == hw else F.adaptive_avg_pool2d(local, hw)
        residual = self.x32_global(pooled) - pooled
        if tuple(residual.shape[-2:]) != tuple(local.shape[-2:]):
            residual = upsample(residual, local)
        return local + residual

    def forward_p16(self, rgb):
        """Keep the entire encoder and attention; stop the FPN after P16."""
        x2 = self.x2_stem(rgb)
        x4 = self.x4_blocks(self.x4_downsample(x2))
        x8 = self.x8_blocks(self.x8_downsample(x4))
        x16 = self.x16_blocks(self.x16_downsample(x8))
        x32 = self._forward_x32(x16)
        p16 = self.refine_x16(self.lateral_x16(x16) + upsample(x32, x16))
        return x2, x4, x8, p16

    def forward(self, rgb):
        x2, x4, x8, p16 = self.forward_p16(rgb)
        p8 = self.refine_x8(self.lateral_x8(x8) + upsample(self.topdown_x16_to_x8(p16), x8))
        p4 = self.refine_x4(self.lateral_x4(x4) + upsample(self.topdown_x8_to_x4(p8), x4))
        return x2, p4, p8, p16


class P2ResidualBlock(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.BatchNorm2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        self.layer_scale = nn.Parameter(torch.full((channels,), 1e-3))

    def forward(self, value):
        residual = self.pointwise(F.gelu(self.norm(self.depthwise(value))))
        return value + self.layer_scale.view(1, -1, 1, 1) * residual


class SegmentationP2(nn.Module):
    architecture_contract = ARCHITECTURE

    def __init__(self):
        super().__init__()
        self.topdown_x4_to_x2 = nn.Conv2d(64, 32, 1)
        self.lateral_x2 = nn.Conv2d(16, 32, 1)
        self.refine_x2 = nn.Sequential(P2ResidualBlock(), P2ResidualBlock())
        self.cradio64_projection = nn.Conv2d(32, 64, 1)

    def forward(self, features):
        x2, p4, p8, p16 = features
        p2 = self.refine_x2(self.lateral_x2(x2) + upsample(self.topdown_x4_to_x2(p4), x2))
        return normalize(self.cradio64_projection(p2))
