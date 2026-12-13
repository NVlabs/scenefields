# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mask sampling must retain sphere support without modifying detections."""
import torch

from scenefields.neural.heads import complete_square_crop
from scenefields.neural.prompts import enclose_robot_prior


def test_visible_prior_support_survives_a_wrong_detection_and_square_expansion():
    # Different samples, including the image boundary and a single occupied cell.
    prior = torch.zeros(2, 8, 16)
    prior[0, 1:7, 9:16] = 1
    prior[1, 0, 0] = 1
    boxes = torch.tensor([[[.1, .3, .2, .4]], [[.5, .5, .6, .6]]])
    original = boxes.clone()
    union = enclose_robot_prior(boxes, (prior, torch.ones(len(prior), dtype=torch.bool)))
    expected = torch.tensor([[[.1, .125, 1., .875]], [[0., 0., .6, .6]]])
    torch.testing.assert_close(union, expected)
    torch.testing.assert_close(boxes, original, rtol=0, atol=0)
    crops = complete_square_crop(union, 1.25, (16, 32))
    assert (crops[..., :2] <= union[..., :2]).all()
    assert (crops[..., 2:] >= union[..., 2:]).all()


def test_empty_and_unavailable_priors_preserve_boxes():
    boxes = torch.tensor([[[.1, .1, .9, .9]]]).repeat(2, 1, 1)
    prior = torch.zeros(2, 8, 16)
    prior[1] = 1
    available = torch.tensor([True, False])
    torch.testing.assert_close(enclose_robot_prior(boxes, (prior, available)), boxes)


def test_full_white_is_available_support_not_a_sentinel():
    from scenefields.neural.prompts import sphere_boxes
    box, validity = sphere_boxes(torch.ones(1, 8, 16))
    torch.testing.assert_close(box, torch.tensor([[[0., 0., 1., 1.]]]))
    assert validity.item() == 1
