# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in regression checks on a built deployment bundle."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from scenefields.neural.trt import TensorRTEngine


@pytest.mark.skipif(
    not os.environ.get("NEURAL_PERCEPTION_TEST_BUNDLE"),
    reason="set NEURAL_PERCEPTION_TEST_BUNDLE to a complete batch-1/2 bundle",
)
def test_duplicate_batch_slots_agree():
    """Catch batched adapter/reformat errors invisible to finite-output smoke."""
    bundle = Path(os.environ["NEURAL_PERCEPTION_TEST_BUNDLE"])
    core = TensorRTEngine(bundle / "shared_core_with_prior_hd720_b2.engine")
    shared = dict(core.inputs, **core.outputs)
    masks = TensorRTEngine(bundle / "shared_masks_with_prior_hd720_b2.engine", shared)
    masks.inputs["object_boxes"][..., :2] = 0.25
    masks.inputs["object_boxes"][..., 2:] = 0.75
    stream = torch.cuda.Stream()
    torch.manual_seed(239)
    for mode in ("empty", "present", "full"):
        for name, tensor in core.inputs.items():
            if "rgb" in name:
                tensor[:1].uniform_()
            else:
                tensor.zero_()
                if mode == "present":
                    tensor[:1, 20:50, 40:80] = 1
                elif mode == "full":
                    tensor.fill_(1)
            tensor[1:].copy_(tensor[:1])
        torch.cuda.synchronize()
        core.enqueue(stream)
        masks.enqueue(stream)
        stream.synchronize()
        for engine in (core, masks):
            for name, value in engine.outputs.items():
                assert bool(torch.isfinite(value).all()), name
                torch.testing.assert_close(
                    value[0], value[1], rtol=0, atol=1e-5, msg=name
                )


@pytest.mark.skipif(
    os.environ.get("NEURAL_PERCEPTION_TEST_TRT") != "1",
    reason="set NEURAL_PERCEPTION_TEST_TRT=1 to build the GridSample regression",
)
def test_opset20_grid_sample_is_bilinear(tmp_path):
    """TRT 10.16 silently parsed ONNX 'linear' as nearest-neighbor."""
    import subprocess
    import sys

    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [
            helper.make_node(
                "GridSample",
                ["image", "grid"],
                ["sample"],
                name="sample_linear",
                mode="linear",
                padding_mode="zeros",
                align_corners=0,
            )
        ],
        "bilinear_regression",
        [
            helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 2, 2]),
            helper.make_tensor_value_info("grid", TensorProto.FLOAT, [1, 1, 1, 2]),
        ],
        [helper.make_tensor_value_info("sample", TensorProto.FLOAT, [1, 1, 1, 1])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10
    )
    path = tmp_path / "sample.onnx"
    onnx.save(model, path)
    engine_path = tmp_path / "sample.engine"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scenefields.neural._build_tensorrt",
            "--onnx",
            str(path),
            "--output",
            str(engine_path),
            "--precision",
            "fp32",
            "--optimization-level",
            "0",
        ],
        check=True,
        capture_output=True,
    )
    engine = TensorRTEngine(engine_path)
    engine.inputs["image"].copy_(
        torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]], device="cuda")
    )
    engine.inputs["grid"].zero_()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    engine.enqueue(stream)
    stream.synchronize()
    torch.testing.assert_close(
        engine.outputs["sample"], torch.full((1, 1, 1, 1), 1.5, device="cuda")
    )


@pytest.mark.skipif(
    os.environ.get("NEURAL_PERCEPTION_TEST_TRT") != "1",
    reason="set NEURAL_PERCEPTION_TEST_TRT=1 to build the prompt-border regression",
)
def test_robot_prompt_border_masks_match_pytorch(tmp_path):
    """TRT 10.13 fused prompt sampling miscomputed the detail ROI at borders."""
    import subprocess
    import sys

    import numpy as np

    from scenefields.neural import load_shared_checkpoint
    from scenefields.neural.export import SegmentationMasksExport
    from scenefields.neural.shared_export import export_graph

    torch.set_num_threads(4)
    torch.manual_seed(73)
    model, _ = load_shared_checkpoint(robot="yam", device="cuda")
    sphere = torch.ones(2, 188, 336, device="cuda")
    sphere[:, 60:140, 100:230] = 0
    inputs = {
        "left_p2": torch.rand(2, 64, 188, 336, device="cuda"),
        "object_p4": torch.rand(2, 64, 94, 168, device="cuda"),
        "robot_p4": torch.rand(2, 64, 94, 168, device="cuda"),
        "robot_sphere": sphere,
        "object_boxes": torch.tensor([.2, .2, .7, .7], device="cuda")[None, None].repeat(2, 24, 1),
        "robot_box": torch.tensor([
            [[0., .64376384, .05431912, .8246648]],
            [[.02088415, .9009362, .07998235, 1.]],
        ], device="cuda"),
        "mask_p8": torch.rand(2, 128, 47, 84, device="cuda"),
    }
    path = tmp_path / "masks.onnx"
    export_graph(SegmentationMasksExport(model), inputs, [
        "object_mask_boxes", "object_mask_logits", "robot_mask_boxes", "robot_mask_logits",
    ], path)
    subprocess.run([
        sys.executable, "-m", "scenefields.neural._build_tensorrt",
        "--onnx", str(path), "--output", str(path.with_suffix(".engine")),
        "--precision", "fp32", "--optimization-level", "0",
    ], check=True)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    runner = TensorRTEngine(path.with_suffix(".engine"), inputs)
    runner.enqueue(stream)
    stream.synchronize()
    with np.load(path.with_suffix(".npz")) as reference:
        for name, value in runner.outputs.items():
            expected = torch.from_numpy(reference["output_" + name]).cuda()
            assert value.isfinite().all(), name
            assert (value - expected).abs().mean().item() < .005, name
