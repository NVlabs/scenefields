# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from scenefields.data import DatasetWriter, Hdf5Dataset, instance_annotations, write_split
from scenefields.robot import rasterize_spheres
from scenefields.scene import capture_rigs, pose_matrix, validate_transform
from scenefields.sdg.validate import validate


def view_record(index=0):
    h, w = 64, 96
    mask = np.zeros((h, w), np.uint16)
    mask[20:40, 30:50] = 1
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[20:40, 30:50] = [40 + index, 180, 50]
    depth = np.ones((h, w), np.float32)
    k = np.array([[60, 0, 47.5], [0, 60, 31.5], [0, 0, 1]], np.float32)
    right = np.eye(4, dtype=np.float32)
    right[0, 3] = 0.06
    robot = np.zeros((h, w), np.uint8)
    robot[10:50, 60:70] = 1
    semantic = np.full((h, w), 3, np.uint8)
    semantic[mask > 0] = 2
    semantic[robot > 0] = 1
    return {
        "rgb_left": rgb,
        "rgb_right": rgb.copy(),
        "depth_left": depth,
        "depth_valid": np.ones((h, w), bool),
        "disparity_left": depth * 3.6,
        "disparity_valid": np.ones((h, w), bool),
        "semantic_mask": semantic,
        "object_instance_mask": mask,
        "robot_mask_left": robot,
        "task_supervision_valid": np.array([True, True, True]),
        "prompt_available": np.array([False]),
        "instances": instance_annotations(mask),
        "calibration/K_left": k,
        "calibration/K_right": k,
        "calibration/T_world_from_left": np.eye(4, dtype=np.float32),
        "calibration/T_world_from_right": right,
        "calibration/baseline_m": np.asarray(0.06, np.float32),
    }


def make_dataset(path, count=8):
    writer = DatasetWriter(
        path, {"rigs": {"front": {}, "side": {}}, "num_scenes": count}, shard_size=3
    )
    for index in range(count):
        writer.append(
            index, {"front": view_record(index), "side": view_record(index)}, {"seed": index}
        )
    writer.close()
    write_split(path)
    return path


def test_optical_pose_and_transform_validation():
    matrix = pose_matrix({"xyz": [0, -1, 1], "look_at": [0, 0, 0]})
    assert np.linalg.det(matrix[:3, :3]) == pytest.approx(1)
    direction = matrix[:3, 2]
    np.testing.assert_allclose(direction, [0, 1 / np.sqrt(2), -1 / np.sqrt(2)])
    with pytest.raises(ValueError):
        validate_transform(np.diag([1, 1, -1, 1]))


def test_synchronized_storage_splits_and_validation(tmp_path):
    path = make_dataset(tmp_path)
    dataset = Hdf5Dataset(path)
    assert len(dataset) == 16
    assert validate(path)["passed"]
    membership = [
        {Hdf5Dataset(path, split=s)[i]["scene_id"] for i in range(len(Hdf5Dataset(path, split=s)))}
        for s in ("train", "validation", "test")
    ]
    assert not membership[0] & membership[1]
    assert not membership[0] & membership[2]
    assert set.union(*membership) == set(range(8))


def test_scene_splits_are_reproducible_and_seeded(tmp_path):
    make_dataset(tmp_path, count=30)
    first = write_split(tmp_path, seed=7)
    assert write_split(tmp_path, seed=7) == first
    assert write_split(tmp_path, seed=8) != first
    assert set().union(*(set(ids) for ids in first.values())) == set(range(30))


def test_resume_commits_complete_scene_records(tmp_path):
    manifest = {"rigs": {"front": {}}, "num_scenes": 2}
    writer = DatasetWriter(tmp_path, manifest, shard_size=3)
    writer.append(0, {"front": view_record()}, {})
    writer._file.close()  # Simulate process loss before atomic shard close.
    writer._file = None
    resumed = DatasetWriter(tmp_path, manifest, shard_size=3, resume=True)
    assert resumed.count == 1
    resumed.append(1, {"front": view_record()}, {})
    resumed.close()
    assert len(Hdf5Dataset(tmp_path)) == 2
    with pytest.raises(ValueError):
        DatasetWriter(tmp_path, {**manifest, "num_scenes": 3}, resume=True)


def test_validator_rejects_scene_leakage(tmp_path):
    make_dataset(tmp_path)
    split = json.loads((tmp_path / "split.json").read_text())
    split["validation"].append(split["train"][0])
    (tmp_path / "split.json").write_text(json.dumps(split))
    assert not validate(tmp_path)["passed"]


def test_sphere_prior_is_unoccluded_and_geometric():
    k = np.array([[60, 0, 47.5], [0, 60, 31.5], [0, 0, 1]])
    mask = rasterize_spheres([[0, 0, 1, 0.1]], k, 96, 64)
    assert mask[32, 48] == 1 and mask[0, 0] == 0
    assert 80 < mask.sum() < 160


def test_repeated_camera_views_stay_in_the_same_physical_scene_split(tmp_path):
    camera = {"id": "front", "kind": "mono"}
    rigs = capture_rigs({"cameras": [camera], "camera_samples_per_scene": 10})
    assert len(rigs) == 10
    assert {rig["physical_camera_id"] for rig in rigs.values()} == {"front"}
    assert {rig["camera_sample_index"] for rig in rigs.values()} == set(range(10))
    writer = DatasetWriter(tmp_path, {"rigs": rigs, "num_scenes": 10}, shard_size=4)
    for scene_id in range(10):
        views = {}
        for sample, key in enumerate(rigs):
            view = view_record(sample)
            for field in (
                "rgb_right",
                "disparity_left",
                "disparity_valid",
                "calibration/K_right",
                "calibration/T_world_from_right",
                "calibration/baseline_m",
            ):
                del view[field]
            view["task_supervision_valid"][-1] = False
            views[key] = view
        writer.append(scene_id, views, {})
    writer.close()
    write_split(tmp_path)
    assert validate(tmp_path)["passed"]
    membership = []
    for split in ("train", "validation", "test"):
        data = Hdf5Dataset(tmp_path, split=split)
        scene_ids = [data[i]["scene_id"] for i in range(len(data))]
        assert all(scene_ids.count(scene_id) == 10 for scene_id in set(scene_ids))
        membership.append(set(scene_ids))
    assert not membership[0] & membership[1]
    assert not membership[0] & membership[2]
    assert not membership[1] & membership[2]
