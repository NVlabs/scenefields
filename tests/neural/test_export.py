# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable shared-core and ROI exports retain the trained PyTorch outputs."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scenefields.neural import load_shared_checkpoint
from scenefields.neural.export import (
    CORE_OUTPUT_NAMES,
    MASK_INPUT_NAMES,
    MASK_OUTPUT_NAMES,
    SegmentationMasksExport,
)
from scenefields.neural.shared_export import export_graph
from scenefields.perception import (
    BUNDLE_FORMAT,
    PRIOR_MODES,
    engine_filenames,
    validate_perception_bundle,
)


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], (("fp16", "fp16"), ("fp32", "fp32"))),
        (["--mask-precision", "bf16"], (("fp16", "bf16"), ("fp32", "bf16"))),
        (
            ["--precision", "fp32", "--without-prior-precision", "fp16"],
            (("fp32", "fp32"), ("fp16", "fp16")),
        ),
    ],
)
def test_build_only_uses_separate_settings_and_minimal_manifest(
    tmp_path, monkeypatch, options, expected
):
    from scenefields.neural import shared_export

    output = tmp_path / "bundle"
    output.mkdir()
    manifest = dict(format=BUNDLE_FORMAT, robot="yam", files={})
    (output / "manifest.json").write_text(json.dumps(manifest))
    (output / "build.json").write_text(
        json.dumps(
            dict(
                precision_by_mode={
                    "with_prior": dict(core="fp16", masks="fp16"),
                    "without_prior": dict(core="fp32", masks="fp32"),
                },
                fp32_stability=True,
                fp32_stereo=False,
            )
        )
    )
    plugin = tmp_path / "plugin.so"
    plugin.write_bytes(b"plugin")
    invocations = []

    def build(command, *, check):
        assert check
        engine = Path(command[command.index("--output") + 1])
        engine.write_bytes(b"engine")
        invocations.append((engine.name, command[command.index("--precision") + 1]))

    monkeypatch.setattr(shared_export.subprocess, "run", build)
    shared_export.main(
        ["--build-only", "--output", str(output), "--plugin-library", str(plugin), *options]
    )
    assert invocations == [
        (name, precision)
        for mode, policy in zip(PRIOR_MODES, expected, strict=True)
        for name, precision in zip(engine_filenames(1, mode), policy, strict=True)
    ]
    assert set(validate_perception_bundle(output)) == {"format", "robot", "files"}


def test_runtime_export_requires_720p(tmp_path):
    from scenefields.neural.shared_export import main

    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path / "bundle"), "--input-hw", "480", "848"])
    assert error.value.code == 2
    assert not (tmp_path / "bundle").exists()


def test_shared_exports_match_pytorch(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.set_num_threads(4)
    torch.manual_seed(28)
    model, _ = load_shared_checkpoint(robot="yam")
    rgb = torch.rand(1, 3, 64, 192)
    sphere = torch.ones(1, 32, 96)
    sphere[:, 10:20, 20:30] = 0
    core = export_graph(
        model,
        dict(left_rgb=rgb, right_rgb=torch.roll(rgb, -8, -1), robot_sphere=sphere),
        ["disparity", *CORE_OUTPUT_NAMES],
        tmp_path / "shared.onnx",
    )
    boxes = torch.tensor([[[-0.05, 0.2, 0.8, 1.1], [0.1, 0.1, 0.5, 0.6]]])
    export_graph(
        SegmentationMasksExport(model),
        dict(zip(MASK_INPUT_NAMES, (*core[1:4], sphere, boxes, core[6], core[8]), strict=True)),
        list(MASK_OUTPUT_NAMES),
        tmp_path / "masks.onnx",
    )
    from scenefields.neural.onnx_stereo import PLUGIN_NAMES, optimize_stereo

    fused, metadata = optimize_stereo(onnx.load(tmp_path / "shared.onnx"))
    assert set(metadata["plugin_names"]) == set(PLUGIN_NAMES)
    assert sum(n.op_type == PLUGIN_NAMES[0] for n in fused.graph.node) == 1
    assert sum(n.op_type == PLUGIN_NAMES[1] for n in fused.graph.node) == 2

    for path in tmp_path.glob("*.onnx"):
        onnx.checker.check_model(onnx.load(path))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with np.load(path.with_suffix(".npz")) as reference:
            actual = session.run(
                None, {x.name: reference["input_" + x.name] for x in session.get_inputs()}
            )
            for output, value in zip(session.get_outputs(), actual, strict=True):
                np.testing.assert_allclose(
                    value, reference["output_" + output.name], atol=5e-4, rtol=5e-4
                )
