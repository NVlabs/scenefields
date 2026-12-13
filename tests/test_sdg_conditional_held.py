# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import trimesh
import yaml

from scenefields.data import DatasetWriter, instance_annotations, write_split
from scenefields.neural.prompts import sphere_boxes
from scenefields.neural.training.augmentation import shift_sphere_prior
from scenefields.neural.training.data import TrainingDataset
from scenefields.scene import file_state, validate_transform
from scenefields.sdg.camera import sample_camera_pose
from scenefields.sdg.conditional import (
    add_conditional_prompts,
    half_resolution_mask,
    validate_conditional_prompts,
)
from scenefields.sdg.render_worker import populate_prompts, rejection_reason
from scenefields.sdg.spheres import prepare_held_object_spheres
from scenefields.sdg.validate import validate


def test_orbit_covers_sides_and_optical_axis_points_at_target():
    camera = {
        "random_view": {
            "radius_m": [0.5, 1.5],
            "target_xyz_m": [0, 0, 0.2],
            "target_jitter_xyz_m": [0, 0, 0],
            "elevation_deg": [5, 85],
        }
    }
    rng = np.random.default_rng(12)
    poses = [sample_camera_pose(camera, rng) for _ in range(512)]
    for pose in poses:
        validate_transform(pose)
        to_target = np.array([0, 0, 0.2]) - pose[:3, 3]
        distance = np.linalg.norm(to_target)
        assert 0.5 <= distance <= 1.5
        np.testing.assert_allclose(pose[:3, 2], to_target / distance, atol=1e-10)
    xyz = np.array([p[:3, 3] for p in poses])
    assert (xyz[:, 0] > 0).any() and (xyz[:, 0] < 0).any()
    assert (xyz[:, 1] > 0).any() and (xyz[:, 1] < 0).any()
    assert xyz[:, 2].max() > 1.3


@pytest.mark.parametrize("radius", [[-1, 1], [2, 1], [np.nan, 1]])
def test_invalid_orbit_rejected(radius):
    with pytest.raises(ValueError):
        sample_camera_pose({"random_view": {"radius_m": radius}}, np.random.default_rng(1))


def sample(held=True):
    robot = np.zeros((32, 32), np.uint8)
    robot[4:20, 4:10] = 1
    obj = np.zeros_like(robot)
    obj[12:18, 10:17] = 3
    view = dict(
        instances=[dict(instance_id=3, scene_instance_id=42)],
        object_instance_mask=obj,
        robot_mask_left=robot,
        robot_sphere_mask_left=robot.copy(),
        **{
            "calibration/T_world_from_left": np.eye(4),
            "calibration/K_left": np.array([[20, 0, 16], [0, 20, 16], [0, 0, 1]]),
        },
    )
    view["semantic_mask"] = np.full_like(robot, 3)
    view["semantic_mask"][obj > 0] = 2
    view["semantic_mask"][robot > 0] = 1
    record = dict(
        interaction=dict(target_scene_instance_id=42) if held else None,
        held_object_spheres_world=[[0, 0, 1, 0.2]] if held else [],
    )
    return record, view


def test_paired_supervision_changes_only_prompted_held_target():
    record, view = sample()
    before = view["object_instance_mask"].copy()
    add_conditional_prompts(record, view)
    validate_conditional_prompts(view)
    np.testing.assert_array_equal(view["object_instance_mask"], before)
    assert view["held_object_mask_left"].sum() == 42
    assert view["robot_with_held_object_mask_left"].sum() == view["robot_mask_left"].sum() + 42
    assert (
        view["robot_with_held_object_sphere_mask_left"].sum() > view["robot_sphere_mask_left"].sum()
    )
    view["robot_with_held_object_mask_left"][0, 0] = 1
    with pytest.raises(ValueError, match="exactly robot union"):
        validate_conditional_prompts(view)


def test_empty_gripper_pair_is_identical():
    record, view = sample(False)
    add_conditional_prompts(record, view)
    validate_conditional_prompts(view)
    assert not view["held_object_mask_left"].any()
    assert not view["held_object_sphere_mask_left"].any()
    np.testing.assert_array_equal(view["robot_with_held_object_mask_left"], view["robot_mask_left"])
    np.testing.assert_array_equal(
        view["robot_with_held_object_sphere_mask_left"], view["robot_sphere_mask_left"]
    )


def test_missing_held_spheres_fails_closed():
    record, view = sample()
    record["held_object_spheres_world"] = []
    with pytest.raises(ValueError, match="requires object spheres"):
        add_conditional_prompts(record, view)


def test_prompt_difference_cannot_disappear_when_downsampled():
    record, view = sample()
    add_conditional_prompts(record, view)
    view["held_object_sphere_mask_left"][:] = 0
    view["held_object_sphere_mask_left"][1, 1] = 1
    view["robot_with_held_object_sphere_mask_left"] = np.maximum(
        view["robot_sphere_mask_left"], view["held_object_sphere_mask_left"]
    )
    with pytest.raises(ValueError, match="half resolution"):
        validate_conditional_prompts(view)


def write_conditional_dataset(root, count=2):
    writer = DatasetWriter(
        root, {"rigs": {"camera": {}}, "num_scenes": count, "conditional_robot_prompts": {}}
    )
    for scene in range(count):
        held = scene % 2 == 0
        record, view = sample(held)
        add_conditional_prompts(record, view)
        view.update(
            rgb_left=np.zeros((32, 32, 3), np.uint8),
            depth_left=np.ones((32, 32), np.float32),
            depth_valid=np.ones((32, 32), bool),
            prompt_available=np.array([True]),
            task_supervision_valid=np.array([True, True, False]),
            instances=instance_annotations(view["object_instance_mask"], {3: 42}),
        )
        writer.append(scene, {"camera": view}, record)
    writer.close()
    write_split(root)


def test_paired_training_targets_dropout_crops_and_jitter(tmp_path):
    write_conditional_dataset(tmp_path)
    assert validate(tmp_path)["passed"]
    dataset = TrainingDataset(
        tmp_path, image_hw=(32, 32), robot_prompts=True, robot_prompt_mode="paired"
    )
    assert len(dataset) == 3  # Empty grippers need only one prompt variant.
    robot, held, empty = (dataset[i] for i in range(3))
    assert robot["scene_id"] == held["scene_id"] != empty["scene_id"]
    assert held["robot"].sum() == robot["robot"].sum() + 42
    assert held["robot_includes_held_object"] and not empty["robot_includes_held_object"]
    for name in ("rgb", "instance", "areas", "boxes", "robot_detection"):
        torch.testing.assert_close(robot[name], held[name])
    box_robot, _ = sphere_boxes(robot["robot_prompt"][None])
    box_held, _ = sphere_boxes(held["robot_prompt"][None])
    assert box_held[0, 0, 2] > box_robot[0, 0, 2]
    shifted = shift_sphere_prior(held["robot_prompt"][None], torch.tensor([[1, -1]]))
    assert not torch.equal(shifted[0], held["robot_prompt"])
    torch.testing.assert_close(held["robot"], dataset[1]["robot"])
    dropped = TrainingDataset(
        tmp_path,
        image_hw=(32, 32),
        robot_prompts=True,
        robot_prompt_mode="paired",
        robot_prompt_dropout=1,
    )[1]
    torch.testing.assert_close(dropped["robot"], robot["robot"])
    torch.testing.assert_close(dropped["robot_detection"], robot["robot_detection"])
    assert dropped["robot_prompt"].eq(1).all()
    assert not dropped["robot_prompt_available"] and not dropped["robot_includes_held_object"]
    only_held = TrainingDataset(
        tmp_path, image_hw=(32, 32), robot_prompts=True, robot_prompt_mode="robot_plus_held_object"
    )
    assert len(only_held) == 2 and only_held[0]["robot_includes_held_object"]


def test_training_rejects_distinction_lost_at_requested_resolution(tmp_path):
    write_conditional_dataset(tmp_path)
    with h5py.File(next((tmp_path / "shards").glob("*.h5")), "r+") as stream:
        group = stream["views/camera"]
        sphere = np.zeros((32, 32), np.uint8)
        sphere[2, 2] = 1  # Survives native half-size sampling, vanishes at 2x2.
        group["held_object_sphere_mask_left"][0] = sphere
        group["robot_with_held_object_sphere_mask_left"][0] = np.maximum(
            sphere, group["robot_sphere_mask_left"][0]
        )
    dataset = TrainingDataset(
        tmp_path, image_hw=(4, 4), robot_prompts=True, robot_prompt_mode="paired"
    )
    with pytest.raises(ValueError, match="training resolution"):
        dataset[1]


@pytest.mark.parametrize("corruption", ["missing", "shape", "nonbinary", "target", "presence"])
def test_conditional_validation_rejects_corrupt_records(corruption):
    record, view = sample()
    add_conditional_prompts(record, view)
    view["scene_metadata"] = record
    if corruption == "missing":
        del view["held_object_mask_left"]
    elif corruption == "shape":
        view["held_object_mask_left"] = view["held_object_mask_left"][:1]
    elif corruption == "nonbinary":
        view["held_object_mask_left"][12, 10] = 2
    elif corruption == "target":
        record["interaction"]["target_scene_instance_id"] = 999
    else:
        view["held_object_present"] = np.array([True])
    with pytest.raises(ValueError):
        validate_conditional_prompts(view)


def test_empty_gripper_rejects_offscreen_spheres():
    record, view = sample(False)
    record["held_object_spheres_world"] = [[100, 100, -1, 0.1]]
    with pytest.raises(ValueError, match="Empty-gripper"):
        add_conditional_prompts(record, view)


@pytest.mark.parametrize(
    "settings",
    [
        {"random_view": []},
        {"random_view": {"roll_deg": [1]}},
        {"jitter": {"rotation_xyz_deg": [-1, 0, 0]}},
    ],
)
def test_camera_sampling_rejects_malformed_settings(settings):
    with pytest.raises(ValueError):
        sample_camera_pose(settings, np.random.default_rng(1))


def test_default_orbit_and_legacy_pose_are_deterministic():
    for camera in ({"random_view": {}}, {"pose": {"xyz": [1, 2, 3]}}):
        first = sample_camera_pose(camera, np.random.default_rng(2))
        second = sample_camera_pose(camera, np.random.default_rng(2))
        np.testing.assert_array_equal(first, second)
        validate_transform(first)
    np.testing.assert_allclose(second[:3, 3], [1, 2, 3])


def test_conditional_variants_share_physical_scene_splits(tmp_path):
    write_conditional_dataset(tmp_path, count=6)
    groups = []
    for split in ("train", "validation", "test"):
        data = TrainingDataset(
            tmp_path, split=split, image_hw=(32, 32), robot_prompts=True, robot_prompt_mode="paired"
        )
        ids = [data[i]["scene_id"] for i in range(len(data))]
        for scene in set(ids):
            assert ids.count(scene) == (2 if scene % 2 == 0 else 1)
        groups.append(set(ids))
    assert set.union(*groups) == set(range(6))
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))


def test_half_resolution_matches_training_resize_for_odd_sizes():
    mask = np.arange(35).reshape(5, 7)
    expected = torch.nn.functional.interpolate(
        torch.tensor(mask)[None, None].float(), size=(2, 3), mode="nearest"
    )[0, 0].numpy()
    np.testing.assert_array_equal(half_resolution_mask(mask), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuRobo sphere fitting requires CUDA")
def test_preparation_produces_scaled_held_spheres_and_training_pairs(tmp_path, monkeypatch):
    """Exercise normal preparation and storage with controlled IK and rendered labels."""
    prepare_module = import_module("scenefields.sdg.prepare")
    mesh = tmp_path / "object.obj"
    trimesh.creation.box([0.4, 0.3, 0.2]).export(mesh)
    root = Path(__file__).resolve().parents[1]
    config = {
        "num_scenes": 1,
        "seed": 3,
        "robot": {
            "urdf": str(root / "examples/assets/toy_arm.urdf"),
            "curobo_robot_config": str(root / "examples/assets/toy_arm.yml"),
            "conditional_held_object_prompts": True,
        },
        "environment": {"table": {"size_m": [1, 1, 0.05]}},
        "objects": {"count_range": [1, 1], "sources": [{"meshes": [str(mesh)]}]},
        "cameras": [
            {
                "id": "camera",
                "kind": "mono",
                "resolution_hw": [32, 32],
                "intrinsics": {"fx": 20, "fy": 20, "cx": 16, "cy": 16},
            }
        ],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    class ControlledGeometry:
        def __init__(self, *args, **kwargs):
            pass

        def update_world(self, world):
            pass

        def forward(self, joints):
            return SimpleNamespace(get_link_spheres=lambda: torch.tensor([[-0.45, -0.2, 1, 0.12]]))

        def full_joints(self, joints):
            return {}

    def interaction(config, objects, *args):
        pose = np.eye(4)
        pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        pose[2, 3] = 1
        objects[0]["T_world_from_object"] = pose.tolist()
        objects[0]["scale"] = 1.5
        return [], {"target_scene_instance_id": objects[0]["scene_instance_id"]}

    monkeypatch.setattr(prepare_module, "RobotGeometry", ControlledGeometry)
    monkeypatch.setattr("scenefields.sdg.grasps.prepare_interaction", interaction)
    catalog = prepare_module.prepare(path, tmp_path / "cache")
    record = json.loads(catalog.read_text())
    actual = np.array(record["held_object_spheres_world"])
    assert len(actual) and (actual[:, 3] > 0).all()
    # Compare against the unit-scale fit in object coordinates, including a nonidentity pose.
    local_record = copy.deepcopy(record)
    local_record["objects"][0].update(scale=1.0, T_world_from_object=np.eye(4).tolist())
    prepare_held_object_spheres(local_record)
    expected = np.array(local_record["held_object_spheres_world"]) * 1.5
    transform = np.array(record["objects"][0]["T_world_from_object"])
    expected[:, :3] = expected[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(actual, expected)
    assert (
        file_state(catalog)
        == json.loads((catalog.parent / "preparation.json").read_text())["pose_catalog"]
    )
    _, view = sample()
    physical_id = record["objects"][0]["scene_instance_id"]
    view["instances"] = instance_annotations(view["object_instance_mask"], {3: physical_id})
    view.update(
        rgb_left=np.zeros((32, 32, 3), np.uint8),
        depth_left=np.ones((32, 32), np.float32),
        depth_valid=np.ones((32, 32), bool),
    )
    populate_prompts(config, record, view)
    assert rejection_reason(config, record, {"camera": view}) is None
    dataset_root = tmp_path / "dataset"
    writer = DatasetWriter(
        dataset_root, {"rigs": {"camera": {}}, "num_scenes": 1, "conditional_robot_prompts": {}}
    )
    writer.append(0, {"camera": view}, record)
    writer.close()
    write_split(dataset_root)
    assert validate(dataset_root)["passed"]
    data = TrainingDataset(
        dataset_root, image_hw=(32, 32), robot_prompts=True, robot_prompt_mode="paired"
    )
    assert len(data) == 2 and data[1]["robot"].sum() > data[0]["robot"].sum()
