# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from scenefields.neural import SegmentationPredictor, StereoPredictor


def test_depth_runs_without_robot_or_seg_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("SCENEFIELDS_SEG_CHECKPOINT", str(tmp_path / "missing.pt"))
    torch.set_num_threads(4)
    predict = StereoPredictor()
    left, right = torch.rand(1, 3, 64, 192), torch.rand(1, 3, 64, 192)
    result = predict(
        left, right, calibration={"K": [[350, 0, 96], [0, 350, 32], [0, 0, 1]], "baseline_m": 0.06}
    )
    assert "mask_probabilities" not in result and "robot" not in result
    good = result["depth_valid"]
    torch.testing.assert_close(result["depth_m"][good], 21 / result["disparity"][good])
    with pytest.raises(ValueError, match="matching"):
        predict(left, right[..., :-1])


def test_segmentation_runs_without_depth_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("SCENEFIELDS_STEREO_CHECKPOINT", str(tmp_path / "missing.pt"))
    torch.set_num_threads(4)
    predict = SegmentationPredictor(robot="yam", score_threshold=1)
    result = predict(torch.rand(1, 3, 64, 192))
    assert "disparity" not in result and "depth_m" not in result
    assert result["robot"] == "yam"
    assert set(result["mask_probabilities"]) == {"object", "robot"}
    assert not result["object_valid"].any()
    assert result["mask_probabilities"]["object"].count_nonzero() == 0


def test_robot_selection_required_only_for_segmentation():
    with pytest.raises(TypeError):
        SegmentationPredictor()


class FixedDisparity(torch.nn.Module):
    def forward(self, left, right):
        return {"disparity": torch.tensor([[[[1.0, 0.0, -1.0, float("nan"), float("inf")]]]])}


def test_invalid_disparity_is_nan_depth_and_not_valid():
    predict = StereoPredictor(model=FixedDisparity())
    rgb = torch.zeros(1, 3, 64, 192)
    result = predict(rgb, rgb, calibration={"K": torch.eye(3), "baseline_m": 2})
    assert result["depth_valid"].tolist() == [[[[True, False, False, False, False]]]]
    assert result["depth_m"][0, 0, 0, 0] == 2
    assert result["depth_m"][0, 0, 0, 1:].isnan().all()


@pytest.mark.parametrize("baseline", [0, -1, float("nan"), float("inf")])
def test_depth_rejects_invalid_calibration(baseline):
    rgb = torch.zeros(1, 3, 64, 192)
    with pytest.raises(ValueError, match="baseline"):
        StereoPredictor(model=FixedDisparity())(
            rgb, rgb, calibration={"K": torch.eye(3), "baseline_m": baseline}
        )
