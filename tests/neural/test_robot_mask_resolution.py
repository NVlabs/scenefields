# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spatial robot-mask upgrades reuse weights and preserve object-mask shape."""

from dataclasses import replace

import pytest
import torch

from scenefields.neural.checkpoint import default_checkpoint, load_shared_checkpoint
from scenefields.neural.config import ModelConfig


def test_robot_mask_config_roundtrip():
    config = ModelConfig(input_hw=(720, 1280), detail_sizes=(28, 128))
    assert ModelConfig(**config.to_dict()) == config
    assert ModelConfig().detail_sizes == (28, 128)
    with pytest.raises(ValueError, match="robot detail size"):
        replace(config, detail_sizes=(28, 96))


@pytest.mark.parametrize("robot", ["yam", "ur10"])
def test_256_checkpoint_reuses_weights_and_keeps_object_masks(tmp_path, robot):
    torch.set_num_threads(4)
    source = torch.load(default_checkpoint(), weights_only=True, map_location="cpu", mmap=True)
    payload = dict(source)
    payload["config"] = ModelConfig(**source["config"]).to_dict()
    payload["config"]["detail_sizes"] = (28, 128)
    path = tmp_path / "robot256.pt"
    torch.save(payload, path)
    model, _ = load_shared_checkpoint(path, robot=robot)
    assert model.robot_head.mask_decoder.detail_size == 128
    assert model.objects.mask_decoder.detail_size == 28
    for name, value in model.robot_head.state_dict().items():
        assert torch.equal(value, source["robots"][robot][name])
    with torch.inference_mode():
        rgb = torch.rand(1, 3, 64, 192)
        prior = torch.ones(1, 32, 96)
        core = model.forward_core(rgb, prior)
        decoded = model.forward_masks(
            *core[:3], prior, torch.tensor([[[0.1, 0.1, 0.8, 0.8]]]), core[5], core[7]
        )
    assert decoded[1].shape == (1, 1, 56, 56)
    assert decoded[3].shape == (1, 1, 256, 256)
    assert all(value.isfinite().all() for value in decoded)
