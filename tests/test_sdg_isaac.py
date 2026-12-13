# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from scenefields.scene import file_state, validate_scene
from scenefields.sdg import isaac


@pytest.mark.parametrize("color", [False, True])
def test_empty_annotations_wait_for_a_complete_capture(color):
    import numpy as np

    with pytest.raises(isaac.UnlabelledGeometryError, match="Incomplete.*annotations"):
        isaac.annotation_array({"data": np.array([])}, (2, 3), "left", color=color)
    shape = (2, 3, 4) if color else (2, 3, 1)
    raw = np.arange(np.prod(shape)).reshape(shape)
    actual = isaac.annotation_array({"data": raw}, (2, 3), "left", color=color)
    np.testing.assert_array_equal(actual, raw[..., :3] if color else raw[..., 0])


def test_depth_annotations_preserve_single_pixel_axes_and_reject_wrong_resolution():
    import numpy as np

    assert isaac.annotation_array(np.ones((1, 3, 1)), (1, 3), "depth").shape == (1, 3)
    with pytest.raises(isaac.UnlabelledGeometryError, match="expected 2x3, got"):
        isaac.annotation_array(np.ones((3, 2)), (2, 3), "depth")


@pytest.mark.parametrize("installed", ["5.1.0.0", "6.0.0.1", "7.0.0.0"])
def test_unsupported_isaac_is_rejected_before_starting_kit(monkeypatch, tmp_path, installed):
    monkeypatch.setattr(isaac, "version", lambda package: installed)
    with pytest.raises(RuntimeError, match="requires Isaac Sim >=6.1,<7; found " + installed):
        isaac.IsaacRenderer({}, tmp_path / "robot.urdf", tmp_path)


def test_prepared_mesh_lookup_skips_obj_parsing_and_reuses_metadata_match(
    monkeypatch, tmp_path
):
    source = tmp_path / "object.obj"
    source.write_text("v 0 0 0\n")
    files = {str(source): file_state(source)}
    output = tmp_path / "usd" / "mesh_000000.usd"
    output.parent.mkdir()
    output.write_text("cached conversion")
    output.with_suffix(".json").write_text(json.dumps(files))
    renderer = isaac.IsaacRenderer.__new__(isaac.IsaacRenderer)
    renderer.cache = tmp_path
    renderer._mesh_files = {str(source): files}
    renderer._mesh_paths = {}

    def unexpected_parse(path):
        pytest.fail("A prepared mesh must not be parsed again during rendering")

    monkeypatch.setattr(isaac, "asset_files", unexpected_parse)
    assert renderer._mesh_usd(source) == output
    renderer._mesh_files.clear()
    assert renderer._mesh_usd(str(source)) == output


def test_mesh_conversion_cache_separates_changed_source_metadata(tmp_path):
    source = tmp_path / "object.obj"
    source.write_text("v 0 0 0\n")
    output = tmp_path / "usd" / "mesh_000000.usd"
    output.parent.mkdir()
    output.write_text("old conversion")
    old = {str(source): file_state(source)}
    output.with_suffix(".json").write_text(json.dumps(old))
    source.write_text("v 1 0 0\nv 0 1 0\n")
    renderer = isaac.IsaacRenderer.__new__(isaac.IsaacRenderer)
    renderer.cache = tmp_path
    renderer._mesh_files = {}
    renderer._mesh_paths = {}
    fresh = output.with_name("mesh_000001.usd")

    def convert(coroutine):
        coroutine.close()
        fresh.write_text("new conversion")
        return True

    renderer._run_async = convert
    assert renderer._mesh_usd(source) == fresh
    assert json.loads(fresh.with_suffix(".json").read_text()) == {str(source): file_state(source)}
    assert output.read_text() == "old conversion"


def test_transient_annotation_failure_is_recaptured_without_accepting_bad_labels():
    import numpy as np

    renderer = isaac.IsaacRenderer.__new__(isaac.IsaacRenderer)
    renderer.config = {"rt_subframes": 4}
    renderer.rigs = {}
    steps = []
    renderer.rep = SimpleNamespace(orchestrator=SimpleNamespace(step=lambda **kw: steps.append(kw)))
    reads = []

    def read(objects, calibrations):
        reads.append(1)
        if len(reads) < 3:
            raise isaac.UnlabelledGeometryError("Unlabelled rendered geometry")
        return {"valid": True}

    renderer._read_views = read
    assert renderer.capture([], np.random.default_rng(0)) == {"valid": True}
    assert len(steps) == 3

    def always_invalid(objects, calibrations):
        raise isaac.UnlabelledGeometryError("Unlabelled rendered geometry")

    renderer._read_views = always_invalid
    with pytest.raises(isaac.UnlabelledGeometryError):
        renderer.capture([], np.random.default_rng(0))
    assert len(steps) == 6


@pytest.mark.parametrize("field", ["camera_samples_per_scene", "rt_subframes"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_capture_settings_require_positive_integers(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        validate_scene({"num_scenes": 1, field: value})


def test_inactive_slots_release_mesh_references():
    import numpy as np

    cleared = []
    hidden = []
    renderer = isaac.IsaacRenderer.__new__(isaac.IsaacRenderer)
    renderer.config = {}
    renderer.joint_ops = {}
    renderer.robot_link_materials = {}
    renderer._slot_sources = {1: "old_a.usd", 2: "old_b.usd"}
    renderer.object_slots = {
        i: SimpleNamespace(GetPath=lambda i=i: f"/World/Object_{i}", slot=i) for i in (1, 2)
    }
    renderer.UsdGeom = SimpleNamespace(
        Imageable=lambda prim: SimpleNamespace(MakeInvisible=lambda: hidden.append(prim.slot))
    )
    renderer.stage = SimpleNamespace(
        GetPrimAtPath=lambda path: SimpleNamespace(
            GetReferences=lambda: SimpleNamespace(ClearReferences=lambda: cleared.append(path))
        )
    )
    renderer.prepare_scene([], {}, np.random.default_rng(0))
    assert hidden == [1, 2]
    assert cleared == ["/World/Object_1/Asset", "/World/Object_2/Asset"]
    assert renderer._slot_sources == {}


def test_mesh_parts_merge_by_owner_and_stale_geometry_is_not_labelled():
    import numpy as np

    paths = {
        "1": "/World/Object_3/Asset/current/mesh_a",
        "2": "/World/Object_3/Asset/current/mesh_b",
        "3": "/World/Robot/base/mesh",
        "4": "/World/Table",
        "5": "/World/Object_8/Asset/old/mesh",
        "6": "/World/Object_3/Asset/deleted/mesh",
        "7": "/World/Object_3/Asset/invisible/mesh",
        "0": "BACKGROUND",
    }
    renderer = isaac.IsaacRenderer.__new__(isaac.IsaacRenderer)
    renderer._geometry_validity = {}
    renderer.stage = SimpleNamespace(
        GetPrimAtPath=lambda path: (
            None
            if "deleted" in path
            else SimpleNamespace(visibility="invisible" if "invisible" in path else "inherited")
        )
    )
    renderer.UsdGeom = SimpleNamespace(
        Tokens=SimpleNamespace(invisible="invisible"),
        Imageable=lambda prim: SimpleNamespace(ComputeVisibility=lambda: prim.visibility),
    )
    masks = renderer._geometry_masks(
        np.array([[1, 2, 3, 4, 5, 6, 7, 0]], np.uint32),
        paths,
        [{"scene_instance_id": 3, "category_id": 0}],
    )
    semantic, instance, physical, categories, invalid = masks
    np.testing.assert_array_equal(semantic, [[2, 2, 1, 3, 0, 0, 0, 0]])
    np.testing.assert_array_equal(instance, [[1, 1, 0, 0, 0, 0, 0, 0]])
    assert physical == {1: 3} and categories == {1: 0}
    assert {item["path"] for item in invalid} == {paths[str(i)] for i in (5, 6, 7)}


@pytest.mark.parametrize('probability, expected', [(0.0, False), (1.0, True), (0.5, None)])
def test_optional_fixed_geometry_visibility_is_resampled_and_recorded(probability, expected):
    import numpy as np

    renderer = isaac.IsaacRenderer.__new__(isaac.IsaacRenderer)
    renderer.config = {'environment': {'fixed': [{'id': 'walls', 'visibility_probability': probability}]}}
    renderer.joint_ops, renderer.object_slots = {}, {}
    renderer.robot_link_materials = {}
    visibility = []
    renderer.stage = SimpleNamespace(GetPrimAtPath=lambda path: path)
    renderer.UsdGeom = SimpleNamespace(Imageable=lambda prim: SimpleNamespace(
        MakeVisible=lambda: visibility.append((prim, True)),
        MakeInvisible=lambda: visibility.append((prim, False))))
    rng = np.random.default_rng(42)
    for _ in range(12):
        renderer._geometry_validity = {'stale': True}
        renderer.prepare_scene([], {}, rng)
        assert renderer._geometry_validity == {}
        assert renderer.scene_appearance['fixed_visibility']['walls'] == visibility[-1][1]
        assert visibility[-1][0] == '/World/Fixed_walls'
    values = {value for _, value in visibility}
    assert values == ({False, True} if expected is None else {expected})


@pytest.mark.parametrize('probability', [-0.1, 1.1, float('nan'), True, 'half'])
def test_fixed_geometry_rejects_invalid_visibility_probability(probability):
    with pytest.raises(ValueError, match='visibility_probability'):
        validate_scene({'num_scenes': 1, 'environment': {'fixed': [
            {'id': 'walls', 'visibility_probability': probability}]}})
