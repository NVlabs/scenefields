# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from scenefields.perception import (
    BUNDLE_FORMAT,
    PERCEPTION_PLUGIN_LIBRARY,
    copy_perception_bundle,
    engine_filenames,
    validate_perception_bundle,
)


def make_bundle(path):
    path.mkdir()
    files = {}
    for name in [*(n for b in (1, 2) for n in engine_filenames(b)), PERCEPTION_PLUGIN_LIBRARY]:
        value = name.encode()
        (path / name).write_bytes(value)
        files[name] = dict(bytes=len(value))
    manifest = dict(
        format=BUNDLE_FORMAT,
        robot="yam",
        files=files,
    )
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def test_shared_bundle_copy_keeps_metadata_and_selected_batch(tmp_path):
    source = make_bundle(tmp_path / "source")
    target = tmp_path / "target"
    copy_perception_bundle(source, target, batches=(1,))
    manifest = validate_perception_bundle(target)
    assert set(manifest["files"]) == {*engine_filenames(1), PERCEPTION_PLUGIN_LIBRARY}


@pytest.mark.parametrize(
    "change", ["engine", "plugin", "robot", "format", "missing_file", "invalid_size"]
)
def test_rejects_invalid_bundle(tmp_path, change):
    path = make_bundle(tmp_path / "source")
    manifest = json.loads((path / "manifest.json").read_text())
    if change in ("engine", "plugin"):
        name = engine_filenames(1)[0] if change == "engine" else PERCEPTION_PLUGIN_LIBRARY
        (path / name).write_bytes(b"truncated")
    elif change == "robot":
        del manifest["robot"]
    elif change == "format":
        manifest.pop("format")
    elif change == "missing_file":
        del manifest["files"][engine_filenames(1)[0]]
    else:
        manifest["files"][engine_filenames(1)[0]]["bytes"] = 0
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        validate_perception_bundle(path)


def test_bundle_metadata_validation_does_not_guarantee_content_identity(tmp_path):
    path = make_bundle(tmp_path / "source")
    plugin = path / PERCEPTION_PLUGIN_LIBRARY
    plugin.write_bytes(b"x" * plugin.stat().st_size)
    assert validate_perception_bundle(path)["format"] == BUNDLE_FORMAT
