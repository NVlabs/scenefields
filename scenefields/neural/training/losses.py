# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stateless mask target preparation and supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..heads import roi_grid, sample_rois


def crop_targets(instance, ids, crops, size):
    sampled = sample_rois(instance[:, None].float(), crops, size, "nearest")[:, :, 0]
    inside = ((roi_grid(crops, size) >= -1) & (roi_grid(crops, size) <= 1)).all(-1)
    return ((sampled.round().long() == ids[..., None, None]) & inside).float(), inside.float()


def aligned_iou(a: Tensor, b: Tensor) -> Tensor:
    intersection = (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
        .clamp_min(0)
        .prod(-1)
    )
    area_a = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
    return intersection / (area_a + area_b - intersection).clamp_min(1e-8)


def aligned_giou(a: Tensor, b: Tensor) -> Tensor:
    intersection = (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
        .clamp_min(0)
        .prod(-1)
    )
    union = (
        (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
        + (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
        - intersection
    )
    enclosure = (
        (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2]))
        .clamp_min(0)
        .prod(-1)
    )
    return intersection / union.clamp_min(1e-8) - (enclosure - union) / enclosure.clamp_min(1e-8)


def boxes_from_mask(mask: Tensor) -> tuple[Tensor, Tensor]:
    _, h, w = mask.shape
    xs = torch.arange(w, device=mask.device)[None, None, :]
    ys = torch.arange(h, device=mask.device)[None, :, None]
    active = mask.bool()
    x0 = torch.where(active, xs, w).amin((-2, -1)).float() / w
    x1 = (torch.where(active, xs, -1).amax((-2, -1)).float() + 1) / w
    y0 = torch.where(active, ys, h).amin((-2, -1)).float() / h
    y1 = (torch.where(active, ys, -1).amax((-2, -1)).float() + 1) / h
    valid = active.flatten(1).any(1)
    boxes = torch.stack((x0, y0, x1, y1), -1)[:, None]
    return torch.where(valid[:, None, None], boxes, torch.zeros_like(boxes)), valid[:, None]


def prepare_mask_targets(instance, ids, crops, size, coarse_hw):
    """Build fixed ground truth for one batch of mask ROIs."""
    target, inside = crop_targets(instance, ids, crops, size)
    b, k = ids.shape
    flat = target.flatten(0, 1)[:, None]
    boundary = (F.max_pool2d(flat, 3, 1, 1) + F.max_pool2d(-flat, 3, 1, 1)).reshape_as(
        target
    ) * inside
    coarse_inside = F.interpolate(
        inside.reshape(b * k, 1, *inside.shape[-2:]),
        size=coarse_hw,
        mode="area",
    ).reshape(b, k, *coarse_hw)
    coarse_target = F.interpolate(
        (target * inside).reshape(b * k, 1, *target.shape[-2:]),
        size=coarse_hw,
        mode="area",
    ).reshape(b, k, *coarse_hw) / coarse_inside.clamp_min(1e-6)
    return target, inside, boundary, coarse_inside, coarse_target


def mask_loss(result: dict, instance: Tensor, ids: Tensor, valid: Tensor) -> tuple[Tensor, dict]:
    targets = prepare_mask_targets(
        instance, ids, result["crops"], result["logits"].shape[-1], result["coarse"].shape[-2:]
    )
    return mask_loss_from_targets(result, valid, targets)


def mask_loss_from_targets(result: dict, valid: Tensor, targets) -> tuple[Tensor, dict]:
    logits, coarse = result["logits"].float(), result["coarse"].float()
    target, inside, boundary, coarse_inside, coarse_target = targets
    valid = valid & (inside.sum((-2, -1)) > 0)

    def mean_instances(values: Tensor) -> Tensor:
        return (values * valid).sum() / valid.sum().clamp_min(1)

    def bce_dice(pred: Tensor, truth: Tensor, weight: Tensor, focal: bool) -> tuple[Tensor, Tensor]:
        ce = F.binary_cross_entropy_with_logits(pred, truth, reduction="none")
        p = pred.sigmoid()
        if focal:
            pt = p * truth + (1 - p) * (1 - truth)
            ce = ce * (0.75 * truth + 0.25 * (1 - truth)) * (1 - pt).square()
        ce = (ce * weight).sum((-2, -1)) / weight.sum((-2, -1)).clamp_min(1.0)
        dice = 1 - (2 * (p * truth * weight).sum((-2, -1)) + 1) / (
            (p * weight).sum((-2, -1)) + (truth * weight).sum((-2, -1)) + 1
        )
        return mean_instances(ce), mean_instances(dice)

    focal, dice = bce_dice(logits, target, inside, True)
    boundary_loss = mean_instances(
        (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * boundary).sum(
            (-2, -1)
        )
        / boundary.sum((-2, -1)).clamp_min(1.0)
    )
    cbce, cdice = bce_dice(coarse, coarse_target, coarse_inside, False)
    total = focal + dice + 0.25 * boundary_loss + 0.25 * (cbce + cdice)
    binary = (logits.detach() >= 0).float()
    intersection = (binary * target * inside).sum((-2, -1))
    union = ((binary + target - binary * target) * inside).sum((-2, -1))
    metrics = {
        "total": total.detach(),
        "focal": focal.detach(),
        "dice": dice.detach(),
        "boundary": boundary_loss.detach(),
        "coarse": (cbce + cdice).detach(),
        "iou": mean_instances(intersection / union.clamp_min(1.0)).detach(),
    }
    return total, metrics
