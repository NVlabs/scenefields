# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA parity for SceneFields center decoding and packed ROI interpolation."""

import ctypes
import os
from pathlib import Path

import pytest
import torch

from scenefields.neural.centernet import decode_centers
from scenefields.neural.heads import sample_rois
from scenefields.neural.trt import load_plugin

pytestmark = pytest.mark.skipif(
    os.environ.get("NEURAL_PERCEPTION_TEST_TRT") != "1",
    reason="set NEURAL_PERCEPTION_TEST_TRT=1 after building perception plugins",
)


@pytest.fixture(scope="module")
def library():
    lib = ctypes.CDLL(str(load_plugin(Path(os.environ["NEURAL_PERCEPTION_PLUGIN_LIBRARY"]))))
    lib.run_center_decode.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    )
    lib.run_roi_sample.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    )
    return lib


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("batch,hw", [(1, (480, 848)), (1, (720, 1280)), (2, (68, 92))])
def test_center_decode_matches_pytorch(library, dtype, batch, hw):
    torch.manual_seed(2711)
    h, w = ((x + 3) // 4 for x in hw)
    heat = (torch.randn(batch, 1, h, w, device="cuda") * 8).to(dtype)
    heat[..., 0, :3] = 20  # Keep equal peaks on a sigmoid-saturation plateau.
    offsets = torch.randn(batch, 2, h, w, device="cuda", dtype=dtype)
    sizes = torch.randn_like(offsets) * 8  # Includes sizes that clamp to zero.
    expected = decode_centers(heat, offsets, sizes, hw)
    quality, boxes = (torch.empty_like(v).contiguous() for v in expected)
    assert (
        library.run_center_decode(
            dtype == torch.float16,
            *(v.data_ptr() for v in (heat, offsets, sizes, quality, boxes)),
            batch,
            h,
            w,
            *hw,
            torch.cuda.current_stream().cuda_stream,
        )
        == 0
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(quality, expected[0], atol=0, rtol=0)
    torch.testing.assert_close(boxes, expected[1], atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("channels,size", [(1, 128), (2, 28), (64, 28), (128, 7)])
def test_packed_rois_preserve_borders_and_batch_order(library, dtype, channels, size):
    torch.manual_seed(2711)
    feature = torch.randn(2, channels, 37, 57, device="cuda", dtype=dtype)
    boxes = torch.tensor([[[-0.2, -0.1, 1.2, 1.1], [0.1, 0.2, 0.4, 0.9]]], device="cuda").repeat(
        2, 1, 1
    )
    expected = sample_rois(feature, boxes, size)
    actual = torch.empty_like(expected).contiguous()
    assert (
        library.run_roi_sample(
            dtype == torch.float16,
            *(v.data_ptr() for v in (feature, boxes, actual)),
            2,
            channels,
            37,
            57,
            2,
            size,
            torch.cuda.current_stream().cuda_stream,
        )
        == 0
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=8e-4, rtol=1e-3)
