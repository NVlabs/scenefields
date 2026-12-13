# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import trimesh

from scenefields.scene import validate_scene
from scenefields.sdg.assets import appearance_files, asset_files, asset_mesh


def scene(tmp_path, appearance):
    return {
        "num_scenes": 1,
        "robot": None,
        "_config_dir": str(tmp_path),
        "appearance": appearance,
        "cameras": [
            {
                "id": "front",
                "kind": "mono",
                "resolution_hw": [480, 848],
                "intrinsics": {"fx": 850, "fy": 850, "cx": 423.5, "cy": 239.5},
            }
        ],
    }


def test_texture_pools_and_hdri_participate_in_provenance(tmp_path):
    for name in ("object.png", "table.jpg", "room.hdr"):
        (tmp_path / name).write_bytes(name.encode())
    config = scene(
        tmp_path,
        {
            "random_materials": True,
            "object_textures": ["object.png"],
            "table_textures": ["table.jpg"],
            "hdris": ["room.hdr"],
        },
    )
    validate_scene(config)
    before = appearance_files(config)
    assert len(before) == 3
    (tmp_path / "table.jpg").write_bytes(b"changed texture")
    after = appearance_files(config)
    assert before[str(tmp_path / "table.jpg")] != after[str(tmp_path / "table.jpg")]
    assert before[str(tmp_path / "object.png")] == after[str(tmp_path / "object.png")]
    config["appearance"]["random_materials"] = False
    with pytest.raises(ValueError, match="requires random_materials"):
        validate_scene(config)


@pytest.mark.parametrize("field", ["object_textures", "table_textures"])
def test_texture_pools_reject_invalid_paths(tmp_path, field):
    with pytest.raises(FileNotFoundError, match=field):
        validate_scene(scene(tmp_path, {"random_materials": True, field: ["absent.png"]}))
    with pytest.raises(ValueError, match="PNG or JPEG"):
        validate_scene(scene(tmp_path, {"random_materials": True, field: ["mesh.glb"]}))
    with pytest.raises(ValueError, match="list of image paths"):
        validate_scene(scene(tmp_path, {"random_materials": True, field: "image.png"}))


def test_cached_geometry_preserves_scale_and_invalidates_changed_file(tmp_path):
    path = tmp_path / "object.glb"
    trimesh.creation.box([0.04, 0.03, 0.005]).export(path)
    record = {
        "source_path": str(path),
        "asset_id": "asset_000000",
        "unit_scale": 1,
        "source_files": asset_files(path),
    }
    scaled = asset_mesh(record, 2)
    np.testing.assert_allclose(scaled.extents, [0.08, 0.06, 0.01])
    scaled.apply_translation([10, 10, 10])
    np.testing.assert_allclose(asset_mesh(record).bounds.mean(axis=0), [0, 0, 0])
    trimesh.creation.box([0.08, 0.03, 0.005]).export(path)
    changed = {**record, "source_files": asset_files(path)}
    np.testing.assert_allclose(asset_mesh(changed).extents, [0.08, 0.03, 0.005])


@pytest.mark.parametrize(
    "palette", [{}, {"grey": [0.2, 0.2]}, {"grey": [0, -1, 0]}, {"grey": [0, np.nan, 0]}]
)
def test_robot_link_colors_reject_invalid_palettes(tmp_path, palette):
    config = scene(tmp_path, {"robot_link_colors": {"camera": palette}})
    (tmp_path / "robot.urdf").write_text("<robot name='test'/>")
    (tmp_path / "robot.yml").write_text("{}")
    config["robot"] = {"urdf": "robot.urdf", "curobo_robot_config": "robot.yml"}
    with pytest.raises(ValueError, match="robot_link_colors"):
        validate_scene(config)


def test_robot_link_colors_require_robot(tmp_path):
    with pytest.raises(ValueError, match="requires a robot"):
        validate_scene(scene(tmp_path, {"robot_link_colors": {"camera": {"black": [0, 0, 0]}}}))
