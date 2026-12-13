# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict loader for the sole shared stereo/segmentation inference checkpoint."""

import os
from pathlib import Path

import torch

from scenefields._checkpoint_archive import validate_checkpoint_archive
from scenefields.perception import MODEL_FORMAT, MODEL_NAME

from .config import ModelConfig

SHARED_CHECKPOINT_FORMAT = MODEL_FORMAT
CHECKPOINT_KEYS = frozenset(
    (
        "format",
        "config",
        "model",
        "robots",
        "robot_detectors",
        "stereo_bn_banks",
    )
)
ROBOTS = (
    "yam",
    "flexiv_enlight",
    "flexiv_rizon4",
    "franka",
    "franka_robotiq85",
    "piper",
    "ur10",
    "ur10_robotiq140",
    "ur10_robotiq85",
)


def default_checkpoint():
    override = os.environ.get("SCENEFIELDS_CHECKPOINT")
    return (
        Path(override).expanduser()
        if override
        else Path(__file__).with_name("checkpoints") / f"{MODEL_NAME}.pt"
    )


def load_shared_checkpoint(path=None, *, robot, device="cpu"):
    from .shared import SharedModel

    if robot not in ROBOTS:
        raise ValueError(f"Unknown robot {robot!r}; choose one of {ROBOTS}")
    path = default_checkpoint() if path is None else Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Weights are distributed separately. "
            "From a source checkout, run python download_checkpoint.py, "
            "or supply a checkpoint path / set SCENEFIELDS_CHECKPOINT."
        )
    validate_checkpoint_archive(path)
    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if (
        not isinstance(payload, dict)
        or set(payload) != CHECKPOINT_KEYS
        or payload.get("format") != SHARED_CHECKPOINT_FORMAT
    ):
        raise ValueError(f"Expected a {SHARED_CHECKPOINT_FORMAT} checkpoint")
    if set(payload["robots"]) != set(ROBOTS):
        raise ValueError("Expected exactly the nine released robot heads")
    if set(payload["robot_detectors"]) != set(ROBOTS):
        raise ValueError("Expected exactly the nine robot center detectors")
    model = SharedModel(robot, ModelConfig(**payload["config"]))
    state = dict(payload["model"])
    state.update({"robot_head." + k: v for k, v in payload["robots"][robot].items()})
    state.update({"robot_detector." + k: v for k, v in payload["robot_detectors"][robot].items()})
    model.load_state_dict(state, strict=True)
    model.stereo.load_batchnorm_banks(payload["stereo_bn_banks"])
    metadata = dict(architecture=model.architecture, robot=robot, config=model.config.to_dict())
    return model.to(device).eval().requires_grad_(False), metadata
