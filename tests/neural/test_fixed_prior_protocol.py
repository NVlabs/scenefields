# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Both fixed variants share one network and skip detection with a prior."""

import pytest
import torch

from scenefields.neural import load_shared_checkpoint
from scenefields.neural.config import ModelConfig
from scenefields.neural.seg import SegmentationHead


def test_robot_detector_runs_only_without_prior_and_objects_are_identical():
    torch.set_num_threads(2)
    model, _ = load_shared_checkpoint(robot="yam")
    rgb = torch.rand(1, 3, 64, 192)
    sphere = torch.zeros(1, 32, 96)
    sphere[:, 8:24, 12:36] = 1
    calls = []
    hook = model.robot_detector.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        absent = model.forward_core(rgb, None)
        supplied = model.forward_core(rgb, sphere)
        empty = model.forward_core(rgb, torch.zeros_like(sphere))
    hook.remove()
    assert len(calls) == 1
    for a, b in zip(absent[:5], supplied[:5]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(supplied[5], torch.tensor([[[0.125, 0.25, 0.375, 0.75]]]))
    assert supplied[6].item() == 1 and empty[6].item() == 0
    assert not hasattr(model.objects, "detector")
    assert not hasattr(model.robot_detector, "prompt")


@pytest.mark.parametrize("objects", [True, False])
def test_mask_p8_is_trainable_without_increasing_feature_width(objects):
    config = ModelConfig(input_hw=(64, 128))
    head = SegmentationHead(config, objects=objects).eval()
    p2 = torch.randn(1, 64, 32, 64)
    p4 = torch.randn(1, 64, 16, 32)
    p8 = torch.randn(1, 128, 8, 16)
    boxes = torch.tensor([[[0.2, 0.3, 0.7, 0.8]]])
    prior = (torch.zeros(1, 32, 64), torch.tensor([False]))
    out = head.masks(p2, p4, boxes, prior, config.input_hw, p8=p8)
    out["logits"].square().mean().backward()
    grad = head.mask_decoder.p8_projection.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
