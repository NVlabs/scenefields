# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SceneFields-owned trained hidden64, two-iteration stereo network."""

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import FeatureBackbone
from .stereo_initial import InitialStereo
from .stereo_refinement import RefinementTail

BN_REFERENCE_SHAPES = {"wvga": (480, 848), "720p": (720, 1280)}


class ResolutionBatchNorm2d(nn.BatchNorm2d):
    """Use stored input-resolution moments without updating or copying buffers."""

    def forward(self, value):
        if self.training:
            raise RuntimeError("Resolution BatchNorm banks are inference-only")
        return F.batch_norm(
            value,
            getattr(self, self.resolution + "_running_mean"),
            getattr(self, self.resolution + "_running_var"),
            self.weight,
            self.bias,
            False,
            0.0,
            self.eps,
        )


class StereoModel(nn.Module):
    architecture = "scenefields-stereo-hidden64-iter2-v1"

    def __init__(self, *, stable_fp16=False):
        super().__init__()
        self.backbone = FeatureBackbone()
        self.stereo = InitialStereo()
        self.refiner = RefinementTail()
        self.batchnorm_resolution = None
        for module in self.backbone.modules():
            module.stable_fp16 = stable_fp16

    def load_batchnorm_banks(self, banks):
        layers = {n: m for n, m in self.named_modules() if isinstance(m, nn.BatchNorm2d)}
        if set(banks) != set(BN_REFERENCE_SHAPES):
            raise ValueError("Expected exactly WVGA and 720p BatchNorm banks")
        for resolution, bank in banks.items():
            if set(bank) != set(layers):
                raise ValueError("BatchNorm bank layers do not match the stereo model")
            for name, layer in layers.items():
                if set(bank[name]) != {"running_mean", "running_var", "num_batches_tracked"}:
                    raise ValueError(f"Invalid BatchNorm statistics: {name}")
                for key, value in bank[name].items():
                    expected = getattr(layer, key)
                    if value.shape != expected.shape or value.dtype != expected.dtype:
                        raise ValueError(f"Invalid BatchNorm tensor: {name}.{key}")
                    if not torch.isfinite(value).all() or (
                        key == "running_var" and (value < 0).any()
                    ):
                        raise ValueError(f"Invalid BatchNorm moments: {name}.{key}")
                    layer.register_buffer(resolution + "_" + key, value.clone(), persistent=False)
                layer.__class__ = ResolutionBatchNorm2d
        self.set_inference_shape(480, 848)

    def set_inference_shape(self, height, width):
        if height <= 0 or width <= 0:
            raise ValueError("Image dimensions must be positive")
        resolution = min(
            BN_REFERENCE_SHAPES,
            key=lambda name: (
                (height - BN_REFERENCE_SHAPES[name][0]) ** 2
                + (width - BN_REFERENCE_SHAPES[name][1]) ** 2
            ),
        )
        for module in self.modules():
            if isinstance(module, ResolutionBatchNorm2d):
                module.resolution = resolution
        self.batchnorm_resolution = resolution
        return resolution

    def forward(self, left, right):
        if left.shape != right.shape or left.ndim != 4 or left.shape[1] != 3:
            raise ValueError("Expected matching Bx3xHxW rectified RGB images")
        # The learned aggregator requires a P4 grid divisible by four. Pad only
        # bottom/right, then crop without changing image-pixel disparity units.
        h, w = left.shape[-2:]
        if self.batchnorm_resolution is not None:
            self.set_inference_shape(h, w)
        if min(h, w) < 64:
            raise ValueError("Stereo images must be at least 64x64")
        padding = (0, max(192, (w + 15) // 16 * 16) - w, 0, (-h) % 16)
        left = F.pad(left, padding, mode="replicate")
        right = F.pad(right, padding, mode="replicate")
        pyramid = self.backbone(torch.cat((left, right)))[1:]
        batch = left.shape[0]
        initial, lp4, rp4, volume = self.stereo(
            [value[:batch] for value in pyramid],
            [value[batch:] for value in pyramid],
        )
        refined, upsampled = self.refiner(left, lp4, rp4, volume, initial / 4.0)
        return {
            "initial_disparity_x4": initial / 4.0,
            "refined_disparity_x4": refined,
            "disparity": upsampled[..., :h, :w],
        }
