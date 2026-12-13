# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A structurally valid mask must still label every pixel with scene geometry."""

import numpy as np
import pytest

from scenefields.data import DatasetWriter
from scenefields.sdg.validate import validate
from tests.test_scene_data import view_record


@pytest.mark.parametrize("unlabelled", [False, True])
def test_visible_geometry_requires_semantic_labels(tmp_path, unlabelled):
    semantic = np.full((4, 4), 3, np.uint8)
    if unlabelled:
        semantic[1, 2] = 0
    view = {
        "rgb_left": np.zeros((4, 4, 3), np.uint8),
        "depth_left": np.ones((4, 4), np.float32),
        "depth_valid": np.ones((4, 4), bool),
        "semantic_mask": semantic,
        "object_instance_mask": np.zeros((4, 4), np.uint16),
        "instances": [],
    }
    writer = DatasetWriter(tmp_path, {"rigs": {"camera": {}}, "num_scenes": 1})
    writer.append(0, {"camera": view}, {})
    writer.close()
    report = validate(tmp_path)
    assert report["passed"] == (not unlabelled)
    if unlabelled:
        assert report["errors"][0]["error"] == "Unlabelled rendered geometry: 1 pixels"


def validate_row(root, view):
    writer = DatasetWriter(root, {"rigs": {"camera": {}}, "num_scenes": 1})
    writer.append(0, {"camera": view}, {})
    writer.close()
    return validate(root)


@pytest.mark.parametrize(
    "corruption",
    ["all_environment", "missing_object", "extra_object", "missing_robot", "robot_object_overlap"],
)
def test_semantic_and_instance_masks_must_agree(tmp_path, corruption):
    view = view_record()
    if corruption == "all_environment":
        view["semantic_mask"][:] = 3
    elif corruption == "missing_object":
        view["object_instance_mask"][:] = 0
    elif corruption == "extra_object":
        view["object_instance_mask"][0, 0] = 1
    elif corruption == "missing_robot":
        view["robot_mask_left"][:] = 0
    else:
        view["robot_mask_left"][view["object_instance_mask"] > 0] = 1
    report = validate_row(tmp_path, view)
    assert not report["passed"]
    assert "must match semantic" in report["errors"][0]["error"]


@pytest.mark.parametrize(
    "key",
    [
        "semantic_mask",
        "object_instance_mask",
        "robot_mask_left",
        "depth_valid",
        "disparity_valid",
        "task_supervision_valid",
        "prompt_available",
    ],
)
def test_float_masks_and_availability_flags_are_rejected(tmp_path, key):
    view = view_record()
    view[key] = view[key].astype(np.float32)
    report = validate_row(tmp_path, view)
    assert not report["passed"] and len(report["errors"]) == 1


@pytest.mark.parametrize(
    "key",
    [
        "semantic_mask",
        "object_instance_mask",
        "robot_mask_left",
        "depth_valid",
        "disparity_valid",
        "disparity_left",
        "rgb_right",
    ],
)
def test_image_field_shapes_are_checked_before_indexing(tmp_path, key):
    view = view_record()
    view[key] = view[key][:1]
    report = validate_row(tmp_path, view)
    assert not report["passed"] and len(report["errors"]) == 1


@pytest.mark.parametrize(
    "corruption",
    [
        "unknown_class",
        "negative_instance",
        "nonbinary_robot",
        "invalid_disparity_depth",
        "integer_depth",
    ],
)
def test_invalid_mask_values_and_depth_are_rejected(tmp_path, corruption):
    view = view_record()
    if corruption == "unknown_class":
        view["semantic_mask"][0, 0] = 255
    elif corruption == "negative_instance":
        view["object_instance_mask"] = view["object_instance_mask"].astype(np.int16)
        view["object_instance_mask"][0, 0] = -1
    elif corruption == "nonbinary_robot":
        view["robot_mask_left"][0, 0] = 2
    elif corruption == "invalid_disparity_depth":
        view["depth_valid"][0, 0] = False
    else:
        view["depth_left"] = view["depth_left"].astype(np.int16)
    assert not validate_row(tmp_path, view)["passed"]


def test_binary_boolean_masks_remain_supported(tmp_path):
    view = view_record()
    view["robot_mask_left"] = view["robot_mask_left"].astype(bool)
    view["robot_sphere_mask_left"] = view["robot_mask_left"].copy()
    assert validate_row(tmp_path, view)["passed"]
