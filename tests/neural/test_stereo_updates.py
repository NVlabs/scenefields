# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical and training contracts of the packaged stereo implementation."""

import torch

from scenefields.neural import load_shared_checkpoint


def test_packaged_disparity_regression():
    torch.set_num_threads(4)
    model, _ = load_shared_checkpoint(robot="yam")
    rgb = torch.rand((1, 3, 64, 192), generator=torch.Generator().manual_seed(493))
    with torch.inference_mode():
        actual = model.stereo(rgb, rgb.roll(-8, -1))["disparity"][0, 0]
    # Golden values for the released checkpoint's frozen stereo weights.
    expected = torch.tensor(
        [
            [7.9948812, 7.9648514, 7.9562979, 7.7844343, 7.7970176],
            [8.1493330, 7.9253950, 7.8652239, 7.8730283, 7.8835740],
            [7.6582880, 7.8701930, 7.8439102, 7.7970924, 7.9752827],
            [8.3061075, 7.8685589, 7.8061385, 7.8214273, 8.0917149],
            [7.9279757, 7.9798675, 7.8588390, 8.0897903, 8.1233664],
        ]
    )
    sample = actual[
        torch.tensor([0, 7, 23, 41, 63])[:, None], torch.tensor([0, 17, 71, 141, 191])[None]
    ]
    torch.testing.assert_close(sample, expected, atol=2e-4, rtol=1e-5)


def test_stereo_update_preserves_segmentation_and_backbone():
    torch.set_num_threads(4)
    model, _ = load_shared_checkpoint(robot="yam")
    prefix = ("stereo.stereo.", "stereo.refiner.")
    fixed = {n: p.clone() for n, p in model.named_parameters() if not n.startswith(prefix)}
    buffers = {n: b.clone() for n, b in model.named_buffers()}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefix))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=1e-5)
    rgb = torch.rand((1, 3, 64, 192), generator=torch.Generator().manual_seed(171))
    prior = torch.ones((1, 32, 96))
    with torch.no_grad():
        before = model.forward_core(rgb, prior)
    result = model.stereo(rgb, rgb.roll(-8, -1))
    (result["disparity"].mean() + result["initial_disparity_x4"].mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert all(p.grad is None for n, p in model.named_parameters() if n in fixed)
    optimizer.step()
    assert all(torch.equal(p, fixed[n]) for n, p in model.named_parameters() if n in fixed)
    assert all(torch.equal(b, buffers[n]) for n, b in model.named_buffers())
    with torch.no_grad():
        after = model.forward_core(rgb, prior)
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
