# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SceneFields segmentation: objects and one explicitly selected robot."""

import torch
from torch import nn

from .config import ModelConfig
from .heads import Projection, SharedP4P2MaskDecoder
from .prompts import enclose_robot_prior, head_prompts


class SegmentationHead(nn.Module):
    def __init__(self, config, *, objects=False):
        super().__init__()
        self.config = config
        self.is_object = objects
        self.image_adapters = nn.ModuleDict({"p4": Projection(config.channels[0], config.width)})
        self.mask_decoder = SharedP4P2MaskDecoder(config, objects=objects)

    def prompts(self, prior):
        return (None, None) if self.is_object else head_prompts(*prior)

    def masks(self, p2, p4, boxes, prior, hw, *, p8):
        crop_boxes = None if self.is_object else enclose_robot_prior(boxes, prior)
        return self.mask_decoder(
            p4, p2, boxes, *self.prompts(prior), hw, crop_boxes=crop_boxes, p8=p8
        )


class SegmentationHeads(nn.Module):
    def __init__(self, robot, config=None):
        super().__init__()
        if not isinstance(robot, str) or not robot:
            raise ValueError("Select one robot by name")
        self.robot = robot
        self.config = config or ModelConfig()
        if self.config.width != 64:
            raise ValueError("The trained segmentation heads require width 64")
        self.objects = SegmentationHead(self.config, objects=True)
        self.robot_head = SegmentationHead(self.config)

    def forward_masks(
        self, p2, object_p4, robot_p4, robot_sphere, object_boxes, robot_box, mask_p8
    ):
        hw = (p2.shape[-2] * 2, p2.shape[-1] * 2)
        sphere = (
            p2.new_zeros((p2.shape[0], *p2.shape[-2:])) if robot_sphere is None else robot_sphere
        )
        available = torch.full(
            (p2.shape[0],), robot_sphere is not None, device=p2.device, dtype=torch.bool
        )
        prior = sphere, available
        result = []
        for head, p4, boxes in (
            (self.objects, object_p4, object_boxes),
            (self.robot_head, robot_p4, robot_box),
        ):
            masks = head.masks(p2, p4, boxes, prior, hw, p8=mask_p8)
            result.extend((masks["crops"], masks["logits"]))
        return tuple(result)
