# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prior misalignment preserves binary masks and cannot wrap at image borders."""

import pytest
import torch

from scenefields.neural.training.augmentation import jitter_sphere_prior, shift_sphere_prior


@pytest.mark.parametrize("dx", [-3, 0, 3])
@pytest.mark.parametrize("dy", [-3, 0, 3])
def test_translation_moves_whole_union_in_all_directions(dx, dy):
    prior = torch.zeros(1, 24, 32)
    prior[0, 8:11, 10:13] = 1
    prior[0, 14:16, 18:20] = 1  # Same translation for held-object and robot spheres.
    expected = torch.zeros_like(prior)
    expected[0, 8 + dy:11 + dy, 10 + dx:13 + dx] = 1
    expected[0, 14 + dy:16 + dy, 18 + dx:20 + dx] = 1
    torch.testing.assert_close(shift_sphere_prior(prior, torch.tensor([[dx, dy]])), expected)


def test_translation_zero_fills_without_border_wrap():
    prior = torch.zeros(2, 8, 10, dtype=torch.bool)
    prior[0, :, 0] = True
    prior[1, :, -1] = True
    shifted = shift_sphere_prior(prior, torch.tensor([[-1, 0], [1, 0]]))
    assert not shifted.any()
    assert prior.sum() == 16


def test_jitter_preserves_unavailable_prompts_and_keeps_some_aligned():
    torch.manual_seed(19)
    prior = torch.zeros(128, 24, 32)
    prior[:, 8:16, 10:20] = 1
    available = torch.ones(128, dtype=torch.bool)
    available[::2] = False
    original = prior.clone()
    shifted = jitter_sphere_prior(prior, available)
    torch.testing.assert_close(prior, original)
    torch.testing.assert_close(shifted[~available], original[~available])
    changed = (shifted != original).flatten(1).any(1)
    assert changed[available].any() and not changed[available].all()
    assert torch.equal(shifted.sum((1, 2)), original.sum((1, 2)))
    assert set(shifted.unique().tolist()) == {0., 1.}


def test_empty_clipped_prior_falls_back_instead_of_changing_availability():
    torch.manual_seed(0)
    prior = torch.ones(32, 1, 1)
    torch.testing.assert_close(
        jitter_sphere_prior(prior, torch.ones(32, dtype=torch.bool), probability=1), prior
    )
