# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-free clutter keeps collision checks, provenance, and metric scale."""

import json

import numpy as np
import pytest
import trimesh
import yaml

from scenefields.scene import validate_scene
from scenefields.sdg.prepare import prepare


def test_robot_free_elevated_support(tmp_path, monkeypatch):
    pytest.importorskip("fcl")
    mesh = tmp_path / "sheet.glb"
    trimesh.creation.box([0.04, 0.03, 0.005]).export(mesh)
    config = {
        "num_scenes": 2,
        "seed": 14,
        "robot": None,
        "environment": {"table": {"size_m": [1, 1, 0.05], "placement_surface_offset_m": 0.008}},
        "objects": {"count_range": [8, 8], "sources": [{"meshes": [str(mesh)], "units": "m"}]},
        "cameras": [
            {
                "id": "front",
                "kind": "stereo",
                "baseline_m": 0.06,
                "resolution_hw": [720, 1280],
                "intrinsics": {"fx": 900, "fy": 900, "cx": 639.5, "cy": 359.5},
            }
        ],
    }
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(config))

    def no_robot(*args, **kwargs):
        pytest.fail("Robot-free scenes must not instantiate cuRobo")

    monkeypatch.setattr("scenefields.sdg.prepare.RobotGeometry", no_robot)
    catalog = prepare(path, tmp_path / "cache")
    records = [json.loads(line) for line in catalog.read_text().splitlines()]
    assert len(records) == 2
    for record in records:
        assert record["joints"] == {} and record["robot_spheres_world"] == []
        assert len(record["objects"]) == 8
        for obj in record["objects"]:
            assert obj["scale"] == 1
            assert np.isclose(obj["T_world_from_object"][2][3], 0.025 + 0.008 + 0.0025 + 0.0001)
    state = json.loads((catalog.parent / "preparation.json").read_text())
    assert state["urdf"] is None
    assert len(state["source_files"]) == 1
    config["interaction"] = {"mode": "tabletop_grasp"}
    with pytest.raises(ValueError, match="requires a robot"):
        validate_scene(config)
    config.pop("interaction")
    config["acceptance"] = {"minimum_robot_pixels_one_view": 1}
    with pytest.raises(ValueError, match="requires a robot"):
        validate_scene(config)


@pytest.mark.parametrize("offset", [-0.01, float("nan"), float("inf")])
def test_invalid_support_height(offset):
    with pytest.raises(ValueError, match="placement_surface_offset_m"):
        validate_scene(
            {
                "num_scenes": 1,
                "robot": None,
                "environment": {"table": {"placement_surface_offset_m": offset}},
            }
        )
