# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import h5py
import numpy as np
import pytest
import torch

from scenefields.data import DatasetWriter, instance_annotations, write_split
from scenefields.legacy_data import LegacyTabletopDataset
from scenefields.neural.training.data import TrainingDataset


def legacy_shard(root, dual=True):
    with h5py.File(root / "tabletop_000000.h5", "w") as stream:
        stream.attrs["valid_frames"] = 8
        stream["frame_id"] = np.arange(8)
        stream.create_dataset(
            "frame_metadata_json",
            data=[json.dumps({"frame": i}) for i in range(8)],
            dtype=h5py.string_dtype(),
        )
        for rig in ("front", "side") if dual else ("camera",):
            group = stream.create_group(f"views/{rig}") if dual else stream
            group["rgb_left"] = np.zeros((8, 64, 96, 3), np.uint8)
            group["rgb_right"] = np.zeros((8, 64, 96, 3), np.uint8)
            group["disparity_left"] = np.full((8, 64, 96), 4, np.float16)
            masks = np.zeros((8, 64, 96), np.uint16)
            masks[:, 16:32, 24:48] = 1
            group["object_instance_mask"] = masks
            group["robot_sphere_mask_left"] = (masks > 0).astype(np.uint8)
            group["instance_id"] = np.tile([1, 0], (8, 1))
            group["category_id"] = np.tile([2, 0], (8, 1))
            group["instance_valid"] = np.tile([True, False], (8, 1))


@pytest.mark.parametrize("dual", [False, True])
def test_legacy_views_keep_scene_splits_and_prompt_availability(tmp_path, dual):
    legacy_shard(tmp_path, dual)
    sets = []
    for split in ("train", "validation", "test"):
        data = LegacyTabletopDataset(tmp_path, split=split)
        sets.append({data[i]["scene_id"] for i in range(len(data))})
    assert not sets[0] & sets[1] and not sets[1] & sets[2] and not sets[0] & sets[2]
    assert set.union(*sets) == set(range(8))
    rig = "front" if dual else "camera"
    data = TrainingDataset(tmp_path, source_format="legacy_tabletop", rig=rig, image_hw=(32, 48))
    result = data[0]
    assert result["robot_prompt"].eq(1).all() and not result["robot_valid"]
    assert result["areas"][0] == 96 and result["categories"][0] == 0
    assert result["disparity"].eq(2).all()  # Horizontal resizing changes pixel disparity.
    prompted = TrainingDataset(
        tmp_path, source_format="legacy_tabletop", rig=rig, image_hw=(32, 48), robot_prompts=True
    )[0]
    assert prompted["robot_prompt"].sum() == 24
    assert torch.isfinite(prompted["rgb"]).all()


def test_stored_priors_require_training_opt_in(tmp_path):
    mask = np.zeros((64, 96), np.uint16)
    mask[16:32, 24:48] = 1
    row = {
        "rgb_left": np.zeros((64, 96, 3), np.uint8),
        "object_instance_mask": mask,
        "robot_sphere_mask_left": (mask > 0).astype(np.uint8),
        "prompt_available": np.array([True]),
        "instances": instance_annotations(mask),
    }
    writer = DatasetWriter(tmp_path, {"rigs": {"camera": {}}, "num_scenes": 3})
    for scene in range(3):
        writer.append(scene, {"camera": row}, {})
    writer.close()
    write_split(tmp_path)
    default = TrainingDataset(tmp_path)[0]
    enabled = TrainingDataset(tmp_path, robot_prompts=True)[0]
    assert default["robot_prompt"].eq(1).all()
    assert 0 < enabled["robot_prompt"].sum() < enabled["robot_prompt"].numel()
