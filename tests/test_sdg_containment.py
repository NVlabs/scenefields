# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed mesh material must reject containment while preserving empty cavities."""

import numpy as np
import pytest
import trimesh

from scenefields.scene import pose_matrix
from scenefields.sdg.collision import CollisionMesh
from scenefields.sdg.placement import PlacementRejected, place_objects
from scenefields.sdg.prepare import validate_target


def asset(mesh, path):
    mesh.export(path)
    return {
        "source_path": str(path),
        "asset_id": path.stem,
        "unit_scale": 1.0,
        "size_range": None,
        "bounds": mesh.bounds.tolist(),
        "category_id": 0,
    }


@pytest.mark.parametrize("in_material", [True, False])
def test_placement_and_target_check_solid_material_and_allow_torus_hole(tmp_path, in_material):
    pytest.importorskip("fcl")
    torus = trimesh.creation.torus(major_radius=0.12, minor_radius=0.04)
    path = tmp_path / "torus.obj"
    torus.export(path)
    transform = pose_matrix(
        {"xyz": [0.03, -0.02, 0.05], "quaternion_wxyz": [np.cos(0.35), 0, 0, np.sin(0.35)]}
    )
    center = transform[:3, :3] @ np.array([0.12 if in_material else 0, 0, 0]) + transform[:3, 3]
    config = {
        "environment": {
            "table": {
                "size_m": [0.5, 0.5, 0.05],
                "placement_region_xy_m": [
                    [center[0] - 0.01, center[0] + 0.01],
                    [center[1] - 0.01, center[1] + 0.01],
                ],
            },
            "fixed": [{"id": "solid", "mesh": str(path), "pose": transform.tolist()}],
        },
        "objects": {"count_range": [1, 1]},
    }
    box = trimesh.creation.box([0.01] * 3)
    record = asset(box, tmp_path / "box.obj")
    if in_material:
        with pytest.raises(PlacementRejected):
            place_objects(config, [record], np.random.default_rng(1))
    else:
        objects = place_objects(config, [record], np.random.default_rng(1))
        validate_target(config, objects)
    target_transform = np.eye(4)
    target_transform[:3, 3] = [*center[:2], 0.0301]
    local_vertices = (box.vertices + target_transform[:3, 3] - transform[:3, 3]) @ transform[:3, :3]
    assert bool(torus.contains(local_vertices).all()) == in_material
    target = {
        **record,
        "scene_instance_id": 1,
        "scale": 1.0,
        "T_world_from_object": target_transform.tolist(),
    }
    if in_material:
        with pytest.raises(PlacementRejected, match="intersects"):
            validate_target(config, [target])
    else:
        validate_target(config, [target])


def test_placement_rejects_an_obstacle_contained_in_the_candidate(tmp_path):
    pytest.importorskip("fcl")
    record = asset(
        trimesh.creation.torus(major_radius=0.12, minor_radius=0.04), tmp_path / "torus.obj"
    )
    config = {
        "environment": {
            "table": {
                "size_m": [0.5, 0.5, 0.05],
                "placement_region_xy_m": [[-0.17, 0.17], [-0.17, 0.17]],
            },
            "fixed": [
                {
                    "id": "box",
                    "primitive": {"box_m": [0.005] * 3},
                    "pose": {"xyz": [0.12, 0, 0.0651]},
                }
            ],
        },
        "objects": {"count_range": [1, 1]},
    }
    with pytest.raises(PlacementRejected):
        place_objects(config, [record], np.random.default_rng(1))


@pytest.mark.parametrize("target_is_ring", [False, True])
def test_target_and_clutter_containment_uses_scaled_transformed_meshes(tmp_path, target_is_ring):
    pytest.importorskip("fcl")
    ring = asset(
        trimesh.creation.torus(major_radius=0.12, minor_radius=0.04), tmp_path / "ring.obj"
    )
    box = asset(trimesh.creation.box([0.01] * 3), tmp_path / "box.obj")
    transform = pose_matrix(
        {"xyz": [0.3, 0.2, 0.25], "quaternion_wxyz": [np.cos(0.25), 0, 0, np.sin(0.25)]}
    )
    ring.update(scene_instance_id=1, scale=2.0, T_world_from_object=transform.tolist())
    box.update(
        scene_instance_id=2,
        scale=1.0,
        T_world_from_object=(transform @ pose_matrix({"xyz": [0.24, 0, 0]})).tolist(),
    )
    config = {"environment": {"table": {"size_m": [2, 2, 0.05], "pose": {"xyz": [0, 0, -0.5]}}}}
    objects = [ring, box] if target_is_ring else [box, ring]
    with pytest.raises(PlacementRejected, match="intersects"):
        validate_target(config, objects)


@pytest.mark.parametrize("swap", [False, True])
def test_containment_checks_every_disconnected_component(swap):
    small = trimesh.creation.box([0.01] * 3)
    embedded = small.copy()
    embedded.apply_translation([0.12, 0, 0])
    parts = trimesh.util.concatenate([small, embedded])  # The first component is in the hole.
    ring = CollisionMesh(trimesh.creation.torus(major_radius=0.12, minor_radius=0.04))
    pieces = CollisionMesh(parts)
    a, b = (ring, pieces) if swap else (pieces, ring)
    assert a.contains_overlap(b, np.eye(4), np.eye(4))


def test_nested_closed_shells_preserve_their_empty_cavity():
    outer = trimesh.creation.box([0.4] * 3)
    inner = trimesh.creation.box([0.2] * 3)
    inner.invert()
    shell = CollisionMesh(trimesh.util.concatenate([outer, inner]))
    probe = CollisionMesh(trimesh.creation.box([0.01] * 3))
    assert not shell.contains_overlap(probe, np.eye(4), np.eye(4))
    assert shell.contains_overlap(probe, np.eye(4), pose_matrix({"xyz": [0.15, 0, 0]}))


def test_open_surfaces_are_not_repaired_into_solids():
    box = trimesh.creation.box([0.4] * 3)
    box.update_faces(np.arange(len(box.faces)) >= 2)
    surface = CollisionMesh(box)
    probe = CollisionMesh(trimesh.creation.box([0.01] * 3))
    assert not surface.solids
    assert not surface.contains_overlap(probe, np.eye(4), np.eye(4))


def test_closed_components_are_kept_when_other_components_are_open():
    torus = trimesh.creation.torus(major_radius=0.12, minor_radius=0.04)
    open_mesh = trimesh.Trimesh(vertices=[[1, 0, 0], [1, 0.1, 0], [1, 0, 0.1]], faces=[[0, 1, 2]])
    surface = CollisionMesh(trimesh.util.concatenate([torus, open_mesh]))
    probe = CollisionMesh(trimesh.creation.box([0.01] * 3))
    assert surface.contains_overlap(probe, np.eye(4), pose_matrix({"xyz": [0.12, 0, 0]}))


def test_uv_seams_do_not_remove_solid_containment():
    box = trimesh.creation.box([0.2] * 3)
    # Triangle-local vertices model a closed visual mesh with duplicated seams.
    seamed = trimesh.Trimesh(
        vertices=box.triangles.reshape(-1, 3),
        faces=np.arange(len(box.faces) * 3).reshape(-1, 3),
        process=False,
    )
    assert not seamed.is_watertight
    shell = CollisionMesh(seamed)
    probe = CollisionMesh(trimesh.creation.box([0.01] * 3))
    assert shell.contains_overlap(probe, np.eye(4), np.eye(4))


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("offset", [0.05, 0.2])
def test_overlapping_or_touching_components_do_not_create_a_false_cavity(invert, offset):
    first = trimesh.creation.box([0.2] * 3)
    second = first.copy()
    second.apply_translation([offset, 0, 0])
    surface = trimesh.util.concatenate([first, second])
    if invert:
        surface.invert()
    solid = CollisionMesh(surface)
    probe = CollisionMesh(trimesh.creation.box([0.01] * 3))
    assert solid.contains_overlap(probe, np.eye(4), np.eye(4))
