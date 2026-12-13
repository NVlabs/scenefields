# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Center geometry, prior invariance, and overlap-preserving peak selection."""

import torch
from torch import nn

from scenefields.neural.centernet import decode_centers
from scenefields.neural.config import ModelConfig
from scenefields.neural.inference import SegmentationPredictor
from scenefields.neural.shared import SharedModel


def test_center_decode_coordinates_and_peaks():
    heat = torch.full((1, 1, 4, 5), -10.0)
    heat[0, 0, 1, 2] = 6.0
    offsets = torch.zeros(1, 2, 4, 5)
    offsets[:, 0] = 0.25
    offsets[:, 1] = 0.75
    sizes = torch.ones_like(offsets)
    sizes[:, 0] = 2.0
    quality, boxes = decode_centers(heat, offsets, sizes, (16, 20))
    assert quality.shape == (1, 20, 1)
    assert quality[0, 7, 0] == 6
    assert quality[0, 6, 0] == -100
    torch.testing.assert_close(boxes[0, 7], torch.tensor([5 / 20, 5 / 16, 13 / 20, 9 / 16]))


def test_centernet_one_backbone_and_prior_independence():
    torch.set_num_threads(2)
    net = SharedModel("yam", ModelConfig(detail_sizes=(28, 128))).eval()
    image = torch.rand(1, 3, 64, 192)
    prior = torch.zeros(1, 32, 96)
    prior[:, 8:24, 24:72] = 1
    calls = []
    hook = net.stereo.backbone.register_forward_hook(lambda m, a, o: calls.append(a[0].shape))
    with torch.inference_mode():
        outputs = net(image, image, prior)
        assert calls == [torch.Size([2, 3, 64, 192])]
        assert outputs[4].shape == (1, 16 * 48, 1)
        assert all(x.isfinite().all() for x in outputs)
        reference = net.forward_core(image, prior)
        alternate = net.forward_core(image, torch.ones_like(prior))
        for a, b in zip(reference[:5], alternate[:5], strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    hook.remove()


def test_centernet_does_not_iou_suppress_distinct_centers():
    class Stub(nn.Module):
        robot = "yam"
        detection_method = "centernet"

        def forward_masks(self, p2, op4, rp4, prior, boxes, robot_box, p8):
            return (
                boxes,
                boxes.new_zeros(1, boxes.shape[1], 2, 2),
                robot_box,
                boxes.new_zeros(1, 1, 2, 2),
            )

    predictor = SegmentationPredictor(robot="yam", model=Stub(), score_threshold=0.2)
    image = torch.zeros(1, 3, 64, 192)
    feature = torch.zeros(1, 1, 1, 1)
    boxes = torch.tensor([[[0.1, 0.1, 0.8, 0.8], [0.1, 0.1, 0.8, 0.8]]])
    result = predictor.decode(
        image,
        None,
        (
            feature,
            feature,
            feature,
            torch.tensor([[[6.0], [5.0]]]),
            boxes,
            boxes[:, :1],
            torch.ones(1),
            feature,
        ),
    )
    assert int(result["object_valid"].sum()) == 2
