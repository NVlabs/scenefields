# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check optical-depth geometry and saved prediction overlays without a GPU."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def viewers():
    return (
        importlib.import_module("examples.visualization.rgbd"),
        importlib.import_module("examples.visualization.predictions"),
    )


def test_unprojection_preserves_colors_and_applies_optical_world_transform(viewers):
    rgbd, _ = viewers
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    depth = np.array([[1, np.nan, 0], [2, -1, 6]], dtype=float)
    k = np.array([[2, 0, 1], [0, 2, 0], [0, 0, 1]], dtype=float)
    transform = np.array([[1, 0, 0, 3], [0, 0, -1, 4], [0, 1, 0, 5], [0, 0, 0, 1]])
    points, colors = rgbd.point_cloud(rgb, depth, k, transform, stride=1, max_depth=5)
    np.testing.assert_allclose(points, [[2.5, 3, 5], [2, 2, 6]])
    np.testing.assert_array_equal(colors, [rgb[0, 0], rgb[1, 0]])


def test_prediction_npz_depth_shape_and_validity_are_respected(viewers, tmp_path):
    rgbd, _ = viewers
    rgb, depth, k, transform = rgbd.demo_rgbd()
    valid = np.zeros_like(depth, dtype=bool)
    valid[10, 20] = True
    path = tmp_path / "prediction.npz"
    np.savez(path, rgb_left=rgb, depth_m=depth[None, None], K=k,
             depth_valid=valid[None, None], T=transform)
    loaded = rgbd.load_rgbd(path)
    points, colors = rgbd.point_cloud(*loaded, stride=1)
    assert points.shape == (1, 3)
    np.testing.assert_array_equal(colors[0], rgb[10, 20])


def test_overlay_includes_multiple_object_instances_and_robot_without_depth(viewers):
    _, predictions = viewers
    rgb = np.full((8, 8, 3), 100, dtype=np.uint8)
    masks = np.zeros((1, 2, 8, 8))
    masks[0, 0, 1, 1] = 1
    masks[0, 1, 6, 6] = 1
    robot = np.zeros((1, 1, 8, 8))
    robot[0, 0, 3, 3] = 1
    image = predictions.overlay(dict(rgb_left=rgb, mask_object=masks, mask_robot=robot))
    assert image[1, 1, 1] > image[1, 1, 0]
    np.testing.assert_array_equal(image[1, 1], image[6, 6])
    assert image[3, 3, 0] > image[3, 3, 1]
    np.testing.assert_array_equal(image[0, 0], rgb[0, 0])


def test_viser_example_imports_do_not_load_robot_viz_or_gpu_stacks():
    code = f'''
import sys
sys.path.insert(0, {str(EXAMPLES.parent)!r})
import examples.visualization.rgbd
import examples.visualization.predictions
for module in ('robot_viz', 'curobo', 'torch', 'scenefields.mapper', 'scenefields.neural'):
    assert module not in sys.modules, module
'''
    subprocess.run([sys.executable, '-I', '-c', code], check=True)


def test_supplied_depth_example_needs_neither_checkpoint(tmp_path):
    env = dict(os.environ)
    env["SCENEFIELDS_SEG_CHECKPOINT"] = str(tmp_path / "absent_seg.pt")
    env["SCENEFIELDS_STEREO_CHECKPOINT"] = str(tmp_path / "absent_stereo.pt")
    output = tmp_path / "external_depth"
    subprocess.run([
        sys.executable, str(EXAMPLES / "pipelines/infer_and_map.py"), "--demo", "--device", "cpu",
        "--depth-source", "ground_truth", "--output", str(output),
    ], env=env, check=True, capture_output=True)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["seg_architecture"] is None and summary["stereo_architecture"] is None
    with np.load(output / "demo.npz") as values:
        np.testing.assert_array_equal(values["depth_m"], np.ones((1, 1, 64, 96)))
        assert "disparity" not in values and "mask_robot" not in values
