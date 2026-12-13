# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prompt ROI indices must not overflow when TensorRT enables FP16 arithmetic."""

import os
import subprocess
import sys

import pytest
import torch
from torch import nn

from scenefields.neural.heads import sample_rois
from scenefields.neural.shared_export import export_graph, sample_rois_for_export


class PromptSampler(nn.Module):
    def forward(self, prior, boxes):
        return sample_rois_for_export(prior, boxes, 56)


def inputs(hw, device="cpu"):
    h, w = hw
    prior = torch.zeros(2, 2, h, w, device=device)
    prior[0, 0, h // 7 : 6 * h // 7, w // 5 : 4 * w // 5] = 1
    prior[1, 0, h // 4 : 3 * h // 4, w // 8 : 7 * w // 8] = 1
    prior[:, 1] = torch.linspace(0, 1, w, device=device)[None, None, :].expand(2, h, w)
    boxes = torch.tensor(
        [
            [[0.0, 0.0, 1.0, 1.0], [-0.1, 0.3, 0.6, 1.3]],
            [[0.2, 0.1, 0.9, 0.8], [0.5, -0.2, 1.2, 0.6]],
        ],
        device=device,
    )
    return dict(prior=prior, boxes=boxes)


@pytest.mark.parametrize("hw", [(188, 336), (240, 424), (360, 640)])
@pytest.mark.parametrize("channels", [1, 2])
def test_prompt_sampler_matches_pixel_center_grid_sample(hw, channels):
    values = inputs(hw)
    values["prior"] = values["prior"][:, :channels].contiguous()
    expected = sample_rois(values["prior"], values["boxes"], 56)
    actual = PromptSampler()(**values)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_exported_flat_pixel_indices_use_integer_arithmetic(tmp_path):
    onnx = pytest.importorskip("onnx")
    path = tmp_path / "sampler.onnx"
    export_graph(PromptSampler(), inputs((360, 640)), ["sampled"], path)
    graph = onnx.shape_inference.infer_shapes(onnx.load(path))
    producers = {v: n for n in graph.graph.node for v in n.output}
    info = {
        v.name: v.type.tensor_type.elem_type
        for v in [*graph.graph.value_info, *graph.graph.input, *graph.graph.output]
    }
    found = 0
    for node in graph.graph.node:
        if node.op_type != "GatherElements":
            continue
        expand = producers[node.input[1]]
        reshape = producers[expand.input[0]]
        add = producers[reshape.input[0]]
        assert add.op_type == "Add"
        assert info[add.output[0]] in (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
        mul = producers[add.input[0]]
        assert mul.op_type == "Mul"
        assert info[mul.output[0]] in (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
        found += 1
    assert found == 4


@pytest.mark.skipif(
    os.environ.get("NEURAL_PERCEPTION_TEST_TRT") != "1", reason="opt-in TensorRT GPU regression"
)
@pytest.mark.parametrize("hw", [(240, 424), (360, 640)])
def test_fp16_prompt_sampling_keeps_large_pixel_indices(tmp_path, hw):
    from scenefields.neural.trt import TensorRTEngine

    values = inputs(hw, "cuda")
    expected = sample_rois(values["prior"], values["boxes"], 56)
    path = tmp_path / "sampler.onnx"
    export_graph(PromptSampler().cuda(), values, ["sampled"], path)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scenefields.neural._build_tensorrt",
            "--onnx",
            str(path),
            "--output",
            str(path.with_suffix(".engine")),
            "--precision",
            "fp16",
            "--disable-tf32",
            "--optimization-level",
            "2",
        ],
        check=True,
    )
    runner = TensorRTEngine(path.with_suffix(".engine"), values)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    runner.enqueue(stream)
    stream.synchronize()
    error = (runner.outputs["sampled"] - expected).abs()
    assert runner.outputs["sampled"].isfinite().all()
    assert float(error.mean()) < 0.002
    assert float(error.max()) < 0.05
