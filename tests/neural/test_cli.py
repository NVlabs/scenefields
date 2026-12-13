# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
from PIL import Image

from scenefields.cli import main


@pytest.mark.parametrize("model", ["stereo", "seg"])
def test_cli_task_views_use_the_shared_checkpoint(tmp_path, monkeypatch, model):
    from scenefields.neural.checkpoint import default_checkpoint

    monkeypatch.setenv("SCENEFIELDS_CHECKPOINT", str(default_checkpoint()))
    left, right = tmp_path / "left.png", tmp_path / "right.png"
    Image.fromarray(np.full((64, 192, 3), 100, dtype=np.uint8)).save(left)
    Image.fromarray(np.full((64, 192, 3), 120, dtype=np.uint8)).save(right)
    camera = tmp_path / "camera.json"
    camera.write_text(
        json.dumps({"K": [[100, 0, 96], [0, 100, 32], [0, 0, 1]], "baseline_m": 0.06})
    )
    output = tmp_path / model
    options = [
        "infer",
        "--model",
        model,
        "--left",
        str(left),
        "--device",
        "cpu",
        "--output",
        str(output),
    ]
    if model == "stereo":
        options += ["--right", str(right), "--camera", str(camera)]
    else:
        options += ["--robot", "yam"]
    main(options)
    report = json.loads((output / "report.json").read_text())
    assert report["model"] == model and report["records"] == 1
    with np.load(next(output.glob("*.npz"))) as arrays:
        if model == "stereo":
            assert "depth_m" in arrays and "disparity" in arrays
            assert "mask_robot" not in arrays
        else:
            assert "mask_robot" in arrays and "object_boxes" in arrays
            assert "disparity" not in arrays and "depth_m" not in arrays


@pytest.mark.parametrize(
    "options",
    [
        ["infer", "--model", "seg", "--left", "missing.png"],
        ["infer", "--model", "stereo", "--left", "missing.png"],
        ["export", "--model", "stereo", "--robot", "yam", "--output", "unused"],
    ],
)
def test_model_specific_argument_errors_precede_loading(options):
    with pytest.raises(SystemExit) as exc:
        main(options)
    assert exc.value.code == 2
