# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from scenefields.neural import load_shared_checkpoint
from scenefields.neural.stereo import StereoModel


def load_stereo_component():
    model, metadata = load_shared_checkpoint(robot="yam")
    return model.stereo, metadata


@pytest.mark.parametrize("hw", [(64, 96), (64, 192), (68, 196)])
def test_stereo_keeps_pixel_units_and_crops_padding(hw):
    torch.set_num_threads(4)
    model, metadata = load_stereo_component()
    assert metadata["architecture"] == "scenefields-model"
    calls = []
    hook = model.refiner.update.register_forward_hook(lambda *args: calls.append(True))
    left, right = torch.rand(1, 3, *hw), torch.rand(1, 3, *hw)
    with torch.inference_mode():
        actual = model(left, right)
        h, w = hw
        padded_left = torch.nn.functional.pad(
            left, (0, max(192, (w + 15) // 16 * 16) - w, 0, -h % 16), mode="replicate"
        )
        padded_right = torch.nn.functional.pad(
            right, (0, max(192, (w + 15) // 16 * 16) - w, 0, -h % 16), mode="replicate"
        )
        full = model(padded_left, padded_right)
    hook.remove()
    assert len(calls) == 4  # Exactly two recurrent updates per invocation.
    assert actual["disparity"].shape == (1, 1, *hw)
    assert all(v.isfinite().all() for v in actual.values())
    torch.testing.assert_close(actual["disparity"], full["disparity"][..., :h, :w])
    with pytest.raises(ValueError, match="matching"):
        model(left, right[..., :-1])


@pytest.mark.parametrize(
    "hw,expected",
    [
        ((376, 672), "wvga"),
        ((480, 848), "wvga"),
        ((600, 1064), "wvga"),
        ((720, 1280), "720p"),
        ((1080, 1920), "720p"),
    ],
)
def test_stereo_uses_nearest_calibrated_bank_without_changing_weights(hw, expected):
    model, _ = load_stereo_component()
    before = {n: v.clone() for n, v in model.state_dict().items()}
    assert model.set_inference_shape(*hw) == expected
    layer = model.backbone.x2_stem[1]
    value = torch.rand(1, 16, 4, 4)
    with torch.inference_mode():
        actual = layer(value)
        reference = torch.nn.functional.batch_norm(
            value,
            getattr(layer, expected + "_running_mean"),
            getattr(layer, expected + "_running_var"),
            layer.weight,
            layer.bias,
            False,
            0.0,
            layer.eps,
        )
    torch.testing.assert_close(actual, reference)
    assert all(torch.equal(before[n], v) for n, v in model.state_dict().items())


@pytest.mark.parametrize("change", ["bank", "layer", "shape", "variance"])
def test_stereo_rejects_invalid_resolution_banks(change):
    from scenefields.neural.checkpoint import default_checkpoint

    payload = torch.load(default_checkpoint(), map_location="cpu", weights_only=True)
    banks = payload["stereo_bn_banks"]
    bank = banks["720p"]
    name = next(iter(bank))
    if change == "bank":
        del banks["720p"]
    elif change == "layer":
        del bank[name]
    elif change == "shape":
        bank[name]["running_mean"] = torch.ones(1)
    else:
        bank[name]["running_var"] = -torch.ones_like(bank[name]["running_var"])
    with pytest.raises(ValueError, match="BatchNorm"):
        StereoModel().load_batchnorm_banks(banks)


def test_stereo_chooses_bank_before_padding(monkeypatch):
    model, _ = load_stereo_component()
    shapes = []
    original = model.set_inference_shape

    def select(height, width):
        shapes.append((height, width))
        return original(height, width)

    monkeypatch.setattr(model, "set_inference_shape", select)
    with torch.inference_mode():
        model(torch.rand(1, 3, 68, 196), torch.rand(1, 3, 68, 196))
    assert shapes == [(68, 196)]
