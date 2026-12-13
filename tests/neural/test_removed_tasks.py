# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the object/robot-only public and data contracts."""
import json

import pytest
import torch

from scenefields import neural
from scenefields.data import Hdf5Dataset
from scenefields.neural import SegmentationPredictor
from scenefields.scene import validate_scene


def test_predictor_exposes_only_object_and_robot_predictions():
    result = SegmentationPredictor(robot="yam", score_threshold=1)(torch.zeros(1, 3, 64, 96))
    assert set(result["mask_probabilities"]) == {"object", "robot"}
    assert set(result["roi_masks"]) == {
        "object_masks", "object_mask_boxes", "robot_masks", "robot_mask_boxes"
    }
    assert "held_prompt_available" not in result
    assert "bin_box" not in result and "held_box" not in result
    with pytest.raises(AttributeError):
        getattr(neural, "HeldObjectPerception")


@pytest.mark.parametrize("mode", ["lifted_grasp", "held_random_joints"])
def test_removed_recipes_fail_before_opening_simulator_or_robot_assets(mode):
    with pytest.raises(ValueError, match="interaction.mode"):
        validate_scene({"interaction": {"mode": mode}})


def test_old_dataset_schema_requires_regeneration(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format": "scenefields.dataset", "schema_version": 1})
    )
    with pytest.raises(ValueError, match="format/schema"):
        Hdf5Dataset(tmp_path)
