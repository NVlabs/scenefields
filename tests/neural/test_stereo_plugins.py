# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in CUDA parity tests for C64 layout and geometry lookup plugins."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest
import torch

from scenefields.neural.stereo_refinement import lookup_neighborhood
from scenefields.neural.trt import load_plugin

pytestmark = pytest.mark.skipif(
    os.environ.get("NEURAL_PERCEPTION_TEST_TRT") != "1",
    reason="set NEURAL_PERCEPTION_TEST_TRT=1 after building plugins/stereo",
)


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("NEURAL_PERCEPTION_PLUGIN_LIBRARY")
    assert path, "NEURAL_PERCEPTION_PLUGIN_LIBRARY must identify the built candidate"
    resolved = load_plugin(Path(path))
    lib = ctypes.CDLL(str(resolved))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.run_layouts.argtypes = [integer, integer] + [ptr] * 5 + [integer] * 3 + [ptr]
    lib.run_lookup_tiled.argtypes = [integer] + [ptr] * 6 + [integer] * 3 + [ptr]
    return lib


@pytest.mark.parametrize("shape", [(2, 7, 66), (1, 96, 168), (1, 180, 320)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_layouts_and_tiled_lookup_match_reference(library, shape, dtype):
    torch.manual_seed(1729)
    batch, height, width = shape
    pixels = batch * height * width
    left = torch.randn(batch, 64, height, width, device="cuda", dtype=dtype)
    right = torch.randn_like(left)
    columns = []
    for disparity in range(48):
        value = torch.zeros(batch, 8, height, width, device="cuda", dtype=dtype)
        if disparity == 0:
            value = (left * right).float().reshape(batch, 8, 8, height, width).mean(2).to(dtype)
        else:
            value[..., disparity:] = (
                (left[..., disparity:] * right[..., :-disparity])
                .float()
                .reshape(batch, 8, 8, height, width - disparity)
                .mean(2)
                .to(dtype)
            )
        columns.append(value)
    volume = torch.stack(columns, dim=2)
    geometry = volume.permute(0, 3, 4, 1, 2).reshape(pixels, 8, 1, 48).contiguous()
    reference = [
        volume.float().mean(1).to(dtype),
        geometry,
        geometry.float().reshape(pixels, 8, 1, 24, 2).mean(-1).to(dtype),
    ]
    stream = torch.cuda.current_stream().cuda_stream
    for hwc8 in (False, True) if dtype == torch.float16 else (False,):
        a = left.permute(0, 2, 3, 1).contiguous() if hwc8 else left
        b = right.permute(0, 2, 3, 1).contiguous() if hwc8 else right
        outputs = [torch.empty_like(x) for x in reference]
        assert (
            library.run_layouts(
                int(dtype == torch.float16),
                int(hwc8),
                a.data_ptr(),
                b.data_ptr(),
                *[x.data_ptr() for x in outputs],
                batch,
                height,
                width,
                stream,
            )
            == 0
        )
        for actual, expected in zip(outputs, reference, strict=True):
            torch.testing.assert_close(
                actual,
                expected,
                atol=2e-3 if dtype == torch.float16 else 3e-5,
                rtol=2e-3 if dtype == torch.float16 else 3e-5,
            )
    correlation = torch.randn(pixels, 1, 1, width, device="cuda", dtype=dtype)
    pooled = correlation.float().reshape(pixels, 1, 1, width // 2, 2).mean(-1).to(dtype)
    disparity = torch.rand(batch, 1, height, width, device="cuda") * 90 - 15
    disparity.flatten()[:8] = torch.tensor(
        [-5.0, 0.0, 0.5, 23.0, 24.0, 47.0, 48.0, 70.0], device="cuda"
    )
    actual = torch.empty(batch, 162, height, width, device="cuda", dtype=dtype)
    inputs = [reference[1], correlation, reference[2], pooled, disparity]
    assert (
        library.run_lookup_tiled(
            int(dtype == torch.float16),
            *[x.data_ptr() for x in inputs],
            actual.data_ptr(),
            batch,
            height,
            width,
            stream,
        )
        == 0
    )
    offsets = torch.arange(-4, 5, device="cuda").float().reshape(1, 1, 9, 1)
    tables = [
        (reference[1].float(), correlation.float()),
        (reference[2].float(), pooled.float()),
    ]
    expected = lookup_neighborhood(tables, disparity, offsets).to(dtype)
    # PyTorch scalar division can use a rounded reciprocal for grid coordinates;
    # the CUDA plugin uses division. At width 320 their one-ULP normalized-grid
    # difference is amplified by unnormalization and interpolation. This is a
    # feature-space tolerance, independent of full-engine disparity/EPE gates.
    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-3 if dtype == torch.float16 else 2e-4,
        rtol=2e-3 if dtype == torch.float16 else 3e-5,
    )
