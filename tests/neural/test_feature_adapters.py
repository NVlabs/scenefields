# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from scenefields.neural.backbone import FeatureBackbone, SegmentationP2
from scenefields.neural.feature_adapters import RGBMatchedFeatureAdapters


@pytest.mark.parametrize("hw", [(64, 96), (68, 100)])
def test_rgb_fusion_parameter_budget_grid_gradients_and_reload(hw):
    torch.manual_seed(23)
    teacher = FeatureBackbone().eval().requires_grad_(False)
    adapters = RGBMatchedFeatureAdapters()
    p2 = SegmentationP2().eval().requires_grad_(False)
    assert sum(p.numel() for p in adapters.parameters()) == 399200
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in adapters.modules())
    saved = {k:v.clone() for k,v in teacher.state_dict().items()}
    rgb = torch.rand(1, 3, *hw)
    with torch.no_grad():
        features = teacher(rgb)
        target_p2 = p2(features)
    original = [f.clone() for f in features]
    output = adapters(features, rgb)
    assert [f.shape for f in output] == [f.shape for f in features]
    loss = sum((a-b).square().mean() for a,b in zip(output, features))
    loss = loss + (p2(output)-target_p2).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapters.parameters())
    assert adapters.rgb_pyramid.stem[0].weight.grad.abs().sum() > 0
    torch.optim.AdamW(adapters.parameters(), lr=.001).step()
    assert all(torch.equal(a,b) for a,b in zip(features,original))
    assert all(torch.equal(v,saved[k]) for k,v in teacher.state_dict().items())
    assert all(p.grad is None for p in teacher.parameters())
    clone = RGBMatchedFeatureAdapters()
    clone.load_state_dict(adapters.state_dict(), strict=True)
    with torch.no_grad():
        for a,b in zip(adapters(features,rgb),clone(features,rgb)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    # The last layer is a signed output projection, with no activation.
    assert all(isinstance(block[-1],torch.nn.Conv2d) for block in adapters.fusion)
    assert adapters.rgb_pyramid.channels == (16, 64, 128, 192)
    for c, depth, block in zip(adapters.channels, (2, 4, 4, 4), adapters.fusion):
        convs = [m for m in block if isinstance(m, torch.nn.Conv2d)]
        assert convs[0].in_channels == 2*c
        assert all(m.out_channels == c for m in convs)
        assert sum(m.kernel_size == (3, 3) and m.groups == c for m in convs) == depth


def test_rgb_fusion_rejects_unaligned_stereo_padding():
    model = RGBMatchedFeatureAdapters()
    features = [torch.zeros(1,c,h,w) for c,h,w in [(16,34,48),(64,17,24),(128,9,12),(192,5,6)]]
    with pytest.raises(ValueError,match="grids must match"):
        model(features, torch.zeros(1,3,64,96))
