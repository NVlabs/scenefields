# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard the first-party center decode and packed ROI export boundaries."""
# ruff: noqa: E402

import copy

import pytest
import torch

onnx = pytest.importorskip("onnx")

from scenefields.neural.checkpoint import load_shared_checkpoint
from scenefields.neural.export import CORE_OUTPUT_NAMES
from scenefields.neural.onnx_centernet import optimize_centernet
from scenefields.neural.shared_export import CenterDenseExport, export_graph


@pytest.fixture(scope="module", params=[True, False], ids=["prior", "image_only"])
def graph(request, tmp_path_factory):
    torch.set_num_threads(2)
    model, _ = load_shared_checkpoint(robot="yam")
    rgb = torch.rand(1, 3, 64, 192)
    inputs = dict(left_rgb=rgb, right_rgb=rgb)
    outputs = ["disparity", *CORE_OUTPUT_NAMES]
    if request.param:
        inputs["robot_sphere"] = torch.ones(1, 32, 96)
    else:
        outputs += ["robot_quality_dense", "robot_boxes_dense"]
    path = tmp_path_factory.mktemp("center_export") / "core.onnx"
    export_graph(CenterDenseExport(model), inputs, outputs, path)
    return onnx.load(path), request.param


def test_center_fusion_preserves_source_weights_and_public_outputs(graph):
    source, prior = graph
    before = source.SerializeToString()
    result, metadata = optimize_centernet(source, input_hw=(64, 192), with_prior=prior)
    assert source.SerializeToString() == before
    assert len(metadata["branches"]) == (1 if prior else 2)
    assert sum(n.op_type == "SceneFieldsCenterDecode" for n in result.graph.node) == len(
        metadata["branches"]
    )
    assert [v.name for v in result.graph.output] == ["disparity", *CORE_OUTPUT_NAMES]
    original = {v.name: v.SerializeToString() for v in source.graph.initializer}
    assert all(v.SerializeToString() == original[v.name] for v in result.graph.initializer)
    onnx.checker.check_model(result)


def test_center_fusion_rejects_wrong_image_grid(graph):
    source, prior = graph
    with pytest.raises(ValueError, match="dimensions disagree"):
        optimize_centernet(source, input_hw=(64, 196), with_prior=prior)


def test_center_fusion_rejects_missing_raw_head(graph):
    source, prior = graph
    changed = copy.deepcopy(source)
    node = next(
        n
        for n in changed.graph.node
        if n.op_type == "Conv" and n.input[1].endswith("object_detector.detector.heat.weight")
    )
    node.input[1] = "unsupported_heat_weights"
    with pytest.raises(ValueError, match="Expected one raw object heat convolution"):
        optimize_centernet(changed, input_hw=(64, 192), with_prior=prior)
