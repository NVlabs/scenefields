# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared graph output names and ROI-mask boundary."""

from torch import nn

CORE_OUTPUT_NAMES = (
    "left_p2",
    "object_p4",
    "robot_p4",
    "object_quality_logits",
    "object_candidate_boxes",
    "robot_box",
    "robot_score",
    "mask_p8",
)
MASK_INPUT_NAMES = (
    "left_p2",
    "object_p4",
    "robot_p4",
    "robot_sphere",
    "object_boxes",
    "robot_box",
    "mask_p8",
)
MASK_OUTPUT_NAMES = (
    "object_mask_boxes",
    "object_mask_logits",
    "robot_mask_boxes",
    "robot_mask_logits",
)


class SegmentationMasksExport(nn.Module):
    def __init__(self, model, *, prior_mode="with_prior"):
        super().__init__()
        if prior_mode not in ("with_prior", "without_prior"):
            raise ValueError("Unknown robot prior mode")
        self.model = model
        self.prior_mode = prior_mode

    def forward(self, left_p2, object_p4, robot_p4, robot_sphere, object_boxes, robot_box, mask_p8):
        return self.model.forward_masks(
            left_p2,
            object_p4,
            robot_p4,
            robot_sphere if self.prior_mode == "with_prior" else None,
            object_boxes,
            robot_box,
            mask_p8,
        )


class SegmentationMasksWithoutPriorExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, left_p2, object_p4, robot_p4, object_boxes, robot_box, mask_p8):
        return self.model.forward_masks(
            left_p2, object_p4, robot_p4, None, object_boxes, robot_box, mask_p8
        )
