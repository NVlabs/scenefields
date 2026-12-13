# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit sphere support and availability; objects are unconditioned."""

import torch


def head_prompts(robot, available, *, objects=False):
    if objects:
        return None, None
    return torch.where(available[:, None, None], robot, 0.0)[:, None], available[:, None]


def enclose_robot_prior(boxes, prior):
    sphere, available = prior
    h, w = sphere.shape[-2:]
    support = sphere > 0.5
    columns, rows = support.any(1), support.any(2)
    x = torch.arange(w, device=sphere.device, dtype=torch.float32)
    y = torch.arange(h, device=sphere.device, dtype=torch.float32)
    bounds = torch.stack(
        (
            torch.where(columns, x, float(w)).amin(1) / w,
            torch.where(rows, y, float(h)).amin(1) / h,
            torch.where(columns, x + 1, 0.0).amax(1) / w,
            torch.where(rows, y + 1, 0.0).amax(1) / h,
        ),
        -1,
    )[:, None]
    usable = available & torch.isfinite(sphere).flatten(1).all(1) & columns.any(1)
    union = torch.cat(
        (
            torch.minimum(boxes[..., :2], bounds[..., :2]),
            torch.maximum(boxes[..., 2:], bounds[..., 2:]),
        ),
        -1,
    )
    return torch.where(usable[:, None, None], union, boxes)


def sphere_boxes(sphere):
    """Normalized occupied-cell bounds and ROI validity, not detection confidence."""
    b, h, w = sphere.shape
    support = sphere > 0.5
    columns, rows = support.any(1), support.any(2)
    x = torch.arange(w, device=sphere.device, dtype=torch.float32)
    y = torch.arange(h, device=sphere.device, dtype=torch.float32)
    valid = columns.any(1)
    boxes = torch.stack(
        (
            torch.where(columns, x, float(w)).amin(1) / w,
            torch.where(rows, y, float(h)).amin(1) / h,
            torch.where(columns, x + 1, 0.0).amax(1) / w,
            torch.where(rows, y + 1, 0.0).amax(1) / h,
        ),
        -1,
    )
    return torch.where(valid[:, None], boxes, 0.0)[:, None], valid.float()
