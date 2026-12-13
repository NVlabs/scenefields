# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise preparation metadata, resume guards, and final dataset promotion."""

import importlib
import json
import os

import pytest
import yaml

from scenefields.data import SCHEMA_VERSION, DatasetWriter, Hdf5Dataset
from scenefields.scene import file_state
from scenefields.sdg import PREPARATION_FORMAT
from tests.test_scene_data import view_record

generation = importlib.import_module("scenefields.sdg.generate")


@pytest.fixture
def prepared(tmp_path):
    source = tmp_path / "object.obj"
    source.write_text("v 0 0 0\n")
    config = {
        "num_scenes": 2,
        "seed": 7,
        "robot": None,
        "output": str(tmp_path / "dataset"),
        "environment": {"table": {"size_m": [1, 1, 0.05]}},
        "objects": {"sources": [{"meshes": [str(source)]}]},
        "cameras": [{
            "id": "front", "kind": "stereo", "baseline_m": 0.06,
            "resolution_hw": [64, 96],
            "intrinsics": {"fx": 60, "fy": 60, "cx": 47.5, "cy": 31.5},
        }],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    cache = tmp_path / "cache"
    cache.mkdir()
    catalog = cache / "poses.jsonl"
    catalog.write_text('{"scene_id": 0}\n{"scene_id": 1}\n')
    state = {
        "format": PREPARATION_FORMAT,
        "config_text": path.read_text(),
        "source_files": {str(source): file_state(source)},
        "pose_catalog": file_state(catalog),
        "urdf": None,
    }
    (cache / "preparation.json").write_text(json.dumps(state))
    return path, cache, source


def test_new_preparation_resumes_and_promotes_a_valid_dataset(prepared, monkeypatch):
    path, cache, _ = prepared

    def synthetic_render(command, environment, staging, completed):
        assert completed == 0
        manifest = json.loads((staging / "manifest.json").read_text())
        writer = DatasetWriter(staging, manifest, resume=True)
        for scene_id in range(2):
            writer.append(scene_id, {"front": view_record(scene_id)}, {})
        writer.close()

    monkeypatch.setattr(generation, "_render_with_restarts", synthetic_render)
    output = generation.generate(path, cache=cache, resume=True)
    data = Hdf5Dataset(output)
    assert len(data) == 2 and data.manifest["schema_version"] == SCHEMA_VERSION == 3
    assert data.manifest["config_text"] == path.read_text()
    assert json.loads((output / "generation_complete.json").read_text())["passed"]
    inventory = json.loads((output / "files.json").read_text())
    assert inventory and all((output / name).stat().st_size == record["bytes"]
                             for name, record in inventory.items())
    assert not output.with_name(output.name + ".staging").exists()


@pytest.mark.parametrize("change", ["config", "source", "poses", "missing_source", "missing_poses", "format"])
def test_resume_rejects_changed_preparation_before_rendering(prepared, monkeypatch, change):
    path, cache, source = prepared
    if change == "config":
        path.write_text(path.read_text() + "# changed configuration text\n")
    elif change in {"source", "poses"}:
        target = source if change == "source" else cache / "poses.jsonl"
        original = target.stat()
        data = target.read_bytes()
        target.write_bytes(b"x" + data[1:])
        os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000))
    elif change.startswith("missing_"):
        (source if change == "missing_source" else cache / "poses.jsonl").unlink()
    else:
        state = json.loads((cache / "preparation.json").read_text())
        state.pop("format")
        (cache / "preparation.json").write_text(json.dumps(state))

    def unexpected_render(*args):
        pytest.fail("Changed preparation reached rendering")

    monkeypatch.setattr(generation, "_render_with_restarts", unexpected_render)
    with pytest.raises(ValueError, match="changed|Unsupported preparation format"):
        generation.generate(path, cache=cache, resume=True)
    assert not path.with_name("dataset.staging").exists()
