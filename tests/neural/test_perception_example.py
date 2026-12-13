# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared-perception example and its saved visualization inputs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.mark.parametrize("calibrated", [False, True])
def test_stereo_example_saves_predictions_without_mapping(tmp_path, calibrated):
    from examples.visualization.predictions import overlay
    from examples.visualization.rgbd import load_rgbd

    root = Path(__file__).resolve().parents[2]
    rgb = np.random.default_rng(0).integers(0, 256, (64, 192, 3), dtype=np.uint8)
    left, right = tmp_path / "left.png", tmp_path / "right.png"
    Image.fromarray(rgb).save(left)
    Image.fromarray(np.roll(rgb, -5, axis=1)).save(right)
    output = tmp_path / "predictions.npz"
    argv = [
        str(root / "examples/perception/infer.py"),
        "--left", str(left), "--right", str(right),
        "--device", "cpu", "--output", str(output),
    ]
    if calibrated:
        camera = tmp_path / "camera.json"
        camera.write_text(json.dumps({
            "K": [[80, 0, 95.5], [0, 80, 31.5], [0, 0, 1]], "baseline_m": 0.0625,
        }))
        argv.extend(["--camera", str(camera)])
    code = """
import runpy
import sys
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
assert "scenefields.mapper" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, *argv], check=True, capture_output=True)
    with np.load(output, allow_pickle=False) as saved:
        assert saved["disparity"].shape == (1, 1, 64, 192)
        assert np.isfinite(saved["disparity"]).all()
        assert {"mask_robot", "mask_object", "object_boxes", "robot_box"} <= set(saved.files)
        assert ("depth_m" in saved) == calibrated
        assert overlay(dict(saved)).shape == rgb.shape
    if calibrated:
        loaded_rgb, depth, intrinsics, _ = load_rgbd(output)
        np.testing.assert_array_equal(loaded_rgb, rgb)
        assert depth.shape == (64, 192) and intrinsics.shape == (3, 3)
