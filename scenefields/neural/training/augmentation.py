# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-only perturbations for sphere conditioning masks."""

import torch


def shift_sphere_prior(prior, offsets_xy):
    """Translate each BxHxW prior by integer (dx, dy), filling borders with zero.

    Positive offsets move the prior right/down. Offsets are measured in prior
    pixels, which are twice as large as RGB pixels for the half-resolution prior.
    RGB and segmentation labels are deliberately not inputs to this operation.
    """
    if prior.ndim != 3 or offsets_xy.shape != (len(prior), 2):
        raise ValueError("Expected BxHxW priors and Bx2 offsets")
    if offsets_xy.dtype not in (torch.int32, torch.int64):
        raise ValueError("Prior translations require integer offsets")
    offsets_xy = offsets_xy.to(device=prior.device)
    b, h, w = prior.shape
    x = torch.arange(w, device=prior.device)[None, None, :] - offsets_xy[:, 0, None, None]
    y = torch.arange(h, device=prior.device)[None, :, None] - offsets_xy[:, 1, None, None]
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    index = (y.clamp(0, h - 1) * w + x.clamp(0, w - 1)).expand(b, h, w)
    sampled = prior.flatten(1).gather(1, index.flatten(1)).reshape_as(prior)
    return torch.where(valid, sampled, 0)


def jitter_sphere_prior(prior, available, *, max_shift=3, probability=0.5):
    """Shift available priors up to +/-3 prior pixels (+/-6 RGB pixels).

    Half of available priors are selected by default; aligned priors and existing
    prompt dropout remain part of training. A clipped-to-empty translation falls
    back to the original prior rather than creating an available but empty prompt.
    Shift an entire selected conditional union together, preserving which object
    the prompt requests. Call only during training, after target routing/dropout.
    """
    if max_shift < 0 or not isinstance(max_shift, int) or not 0 <= probability <= 1:
        raise ValueError("Expected nonnegative integer max_shift and probability in [0, 1]")
    if prior.ndim != 3 or available.shape != (len(prior),):
        raise ValueError("Expected BxHxW priors and B availability flags")
    if max_shift == 0 or probability == 0:
        return prior
    offsets = torch.randint(-max_shift, max_shift + 1, (len(prior), 2), device=prior.device)
    selected = available.to(device=prior.device, dtype=torch.bool) & (
        torch.rand(len(prior), device=prior.device) < probability
    )
    shifted = shift_sphere_prior(prior, offsets)
    selected &= shifted.flatten(1).any(1)
    return torch.where(selected[:, None, None], shifted, prior)
