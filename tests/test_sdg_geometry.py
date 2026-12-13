# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import trimesh

from scenefields.sdg.assets import asset_files
from scenefields.sdg.contact import ContactRejected, GripperContact
from scenefields.sdg.urdf import complete_joints


def test_procedural_cache_reuses_exact_recipe_and_separates_changes(tmp_path, monkeypatch):
    pytest.importorskip("scene_synthesizer")
    from scenefields.sdg import _procedural

    spec = {"family": "box", "parameters": {"extents": [0.04, 0.03, 0.02]}}
    first = _procedural.materialize(tmp_path, spec)
    original = (tmp_path / first["mesh"]).read_bytes()
    assert _procedural.materialize(tmp_path, spec) == first
    changed = _procedural.materialize(
        tmp_path, {"family": "box", "parameters": {"extents": [0.08, 0.03, 0.02]}}
    )
    assert changed["mesh"] != first["mesh"]
    monkeypatch.setattr(_procedural, "ASSET_VERSION", _procedural.ASSET_VERSION + 1)
    assert _procedural.materialize(tmp_path, spec)["mesh"] not in {first["mesh"], changed["mesh"]}
    assert (tmp_path / first["mesh"]).read_bytes() == original


def test_external_materials_participate_in_asset_identity(tmp_path):
    mesh, material, texture = (tmp_path / name for name in ("object.obj", "color.mtl", "color.png"))
    mesh.write_text("mtllib color.mtl\nv 0 0 0\n")
    material.write_text("newmtl surface\nmap_Kd color.png\n")
    texture.write_bytes(b"first")
    before = asset_files(mesh)
    texture.write_bytes(b"changed")
    after = asset_files(mesh)
    assert len(before) == 3 and before[str(mesh)] == after[str(mesh)]
    assert before[str(texture)] != after[str(texture)]


def test_mimic_closure_and_bilateral_contact(tmp_path):
    pytest.importorskip("fcl")
    pytest.importorskip("yourdfpy")
    path = tmp_path / "gripper.urdf"
    path.write_text("""<robot name="gripper">
      <link name="base"/>
      <link name="left_pad"><collision><geometry><box size="0.02 0.08 0.08"/></geometry></collision></link>
      <link name="right_pad"><collision><geometry><box size="0.02 0.08 0.08"/></geometry></collision></link>
      <joint name="opening" type="prismatic"><parent link="base"/><child link="left_pad"/>
        <axis xyz="1 0 0"/><limit lower="0" upper="0.06" effort="1" velocity="1"/></joint>
      <joint name="mimic" type="prismatic"><parent link="base"/><child link="right_pad"/>
        <axis xyz="-1 0 0"/><limit lower="0" upper="0.06" effort="1" velocity="1"/>
        <mimic joint="opening"/></joint></robot>""")
    contact = GripperContact(
        path,
        {
            "joint": "opening",
            "open": 0.06,
            "closed": 0.025,
            "steps": 512,
            "pad_links": ["left_pad", "right_pad"],
        },
    )
    state, metrics = contact.close(
        {"opening": 0.06}, trimesh.creation.box([0.04, 0.04, 0.04]), np.eye(4)
    )
    assert all(0.0001 <= gap <= 0.0005 for gap in metrics["pad_distances_m"])
    full = complete_joints(state, {"mimic": {"mimic": {"joint": "opening"}}})
    assert full["mimic"] == state["opening"]
    shifted = np.eye(4)
    shifted[1, 3] = 0.2
    with pytest.raises(ContactRejected):
        contact.close({"opening": 0.06}, trimesh.creation.box([0.04, 0.04, 0.04]), shifted)
