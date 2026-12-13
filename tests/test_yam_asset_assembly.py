# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest

from examples.reference.assemble_yam_wrist_camera import camera_visual_parts, verify_prepared_input


def test_unverified_local_urdf_is_rejected_before_assembly(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text('<robot name="yam"/>')
    with pytest.raises(FileNotFoundError, match="prepared-model manifest"):
        verify_prepared_input(urdf)


def test_prepared_model_detects_changed_mesh(tmp_path):
    urdf = tmp_path / "robot.urdf"
    mesh = tmp_path / "part.stl"
    urdf.write_text(
        '<robot name="yam"><link name="base"><visual><geometry>'
        '<mesh filename="part.stl"/></geometry></visual></link></robot>'
    )
    mesh.write_bytes(b"original geometry")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (urdf, mesh)}}
        )
    )
    assert verify_prepared_input(urdf) == manifest
    mesh.write_bytes(b"different geometry")
    with pytest.raises(ValueError, match="checksum differs.*part.stl"):
        verify_prepared_input(urdf)


def test_camera_front_partition_preserves_surface_and_silver_back():
    import numpy as np
    import trimesh

    body = trimesh.creation.box(extents=[0.042, 0.042, 0.023])
    body.apply_translation([0.009, 0, -0.0115])
    original = body.triangles.copy()
    parts = camera_visual_parts(body)
    np.testing.assert_array_equal(body.triangles, original)
    assert sum(m.area for m in parts.values()) == pytest.approx(body.area, rel=1e-6)
    assert parts["front"].area > 0.001
    assert parts["front"].vertices[:, 2].min() > -1e-6
    assert parts["housing"].vertices[:, 2].min() == pytest.approx(-0.023)
    assert parts["housing"].bounds == pytest.approx(body.bounds)
