# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from scenefields.neural import load_shared_checkpoint
from scenefields.neural.backbone import FeatureBackbone
from scenefields.neural.checkpoint import (
    CHECKPOINT_KEYS,
    ROBOTS,
    SHARED_CHECKPOINT_FORMAT,
    default_checkpoint,
)
from scenefields.perception import MODEL_NAME


@pytest.mark.parametrize("robot", ROBOTS)
def test_one_backbone_and_only_selected_robot(robot):
    torch.set_num_threads(4)
    model, metadata = load_shared_checkpoint(robot=robot)
    assert model.robot == robot and metadata["architecture"] == model.architecture
    assert not hasattr(model, "robots")
    assert sum(isinstance(m, FeatureBackbone) for m in model.modules()) == 1
    source = torch.load(default_checkpoint(), weights_only=True, map_location="cpu", mmap=True)
    for name, value in model.robot_head.state_dict().items():
        assert torch.equal(value, source["robots"][robot][name])
    with torch.inference_mode():
        rgb = torch.rand(1, 3, 64, 192)
        prior = torch.ones(1, 32, 96)
        calls = []
        hook = model.stereo.backbone.register_forward_hook(lambda m, a, o: calls.append(a[0].shape))
        output = model(rgb, rgb, prior)
        hook.remove()
        assert len(calls) == 1 and calls[0][0] == 2
        masks = model.forward_masks(
            *output[1:4], prior, torch.tensor([[[0.1, 0.1, 0.8, 0.8]]]), output[6], output[8]
        )
        assert all(v.isfinite().all() for v in (*output, *masks))
        assert output[0].shape == (1, 1, 64, 192)


def test_missing_checkpoint_explains_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_checkpoint.py"):
        load_shared_checkpoint(tmp_path / "missing.pt", robot="yam")


def test_damaged_archive_is_rejected_before_pytorch_load(tmp_path, monkeypatch):
    path = tmp_path / "damaged.pt"
    torch.save({"marker": "corruption-fixture"}, path)
    data = path.read_bytes()
    index = data.index(b"corruption-fixture")
    path.write_bytes(data[:index] + b"x" + data[index + 1 :])

    def unexpected_load(*args, **kwargs):
        pytest.fail("Damaged archive reached torch.load")

    monkeypatch.setattr(torch, "load", unexpected_load)
    with pytest.raises(ValueError, match="Invalid checkpoint archive record"):
        load_shared_checkpoint(path, robot="yam")


def test_checkpoint_matches_inference_manifest():
    path = default_checkpoint()
    payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert set(payload) == CHECKPOINT_KEYS
    assert set(payload["robots"]) == set(ROBOTS)
    assert not any("feature_source" in n for n in payload["model"])
    assert list(path.parent.glob("*.pt")) == [path]
    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "checkpoints/manifest.json").read_text()
    )
    assert set(manifest) == {MODEL_NAME}
    assert set(manifest[MODEL_NAME]) == {"path", "url", "bytes"}
    assert path.stat().st_size == manifest[MODEL_NAME]["bytes"]
    assert payload["format"] == SHARED_CHECKPOINT_FORMAT
    assert set(payload["robot_detectors"]) == set(ROBOTS)


@pytest.mark.parametrize(
    "change", ["missing", "shape", "extra", "robots", "detectors", "training_state", "format"]
)
def test_rejects_incompatible_checkpoint(tmp_path, change):
    payload = torch.load(default_checkpoint(), weights_only=True, map_location="cpu", mmap=True)
    if change == "missing":
        del payload["model"]["stereo.backbone.x2_stem.0.weight"]
    elif change == "shape":
        payload["model"]["stereo.backbone.x2_stem.0.weight"] = torch.zeros(1)
    elif change == "extra":
        payload["model"]["extra"] = torch.zeros(1)
    elif change == "robots":
        del payload["robots"]["franka"]
    elif change == "detectors":
        del payload["robot_detectors"]["ur10"]
    elif change == "training_state":
        payload["optimizer"] = {}
    else:
        payload["format"] = "unsupported-checkpoint-format"
    path = tmp_path / "bad.pt"
    torch.save(payload, path)
    with pytest.raises((ValueError, RuntimeError)):
        load_shared_checkpoint(path, robot="yam")


def test_unknown_robot_rejected():
    with pytest.raises(ValueError, match="Unknown robot"):
        load_shared_checkpoint(robot="unknown")


def test_robot_prompt_does_not_change_objects():
    model, _ = load_shared_checkpoint(robot="yam")
    rgb = torch.rand(1, 3, 64, 192)
    missing = torch.ones(1, 32, 96)
    supplied = torch.zeros_like(missing)
    supplied[:, 8:24, 12:36] = 1
    with torch.inference_mode():
        a, b = model.forward_core(rgb, missing), model.forward_core(rgb, supplied)
    for x, y in zip(a[:5], b[:5]):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
