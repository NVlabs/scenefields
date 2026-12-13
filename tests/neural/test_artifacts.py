# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest

from scenefields.neural.artifacts import promote_bundle
from scenefields.perception import BUNDLE_FORMAT, engine_filenames


def bundle(root, name):
    path = root / name
    path.mkdir()
    files = {}
    from scenefields.perception import PERCEPTION_PLUGIN_LIBRARY

    for filename in [*(n for b in (1, 2) for n in engine_filenames(b)), PERCEPTION_PLUGIN_LIBRARY]:
        data = (name + filename).encode()
        (path / filename).write_bytes(data)
        files[filename] = dict(bytes=len(data))
    (path / "manifest.json").write_text(
        json.dumps(
            dict(
                format=BUNDLE_FORMAT,
                robot="yam",
                files=files,
            )
        )
    )
    return path


def test_promotion_preserves_previous_bundle_and_rejects_corruption(tmp_path):
    old = bundle(tmp_path, "old")
    new = bundle(tmp_path, "new")
    selected = tmp_path / "exports"
    promote_bundle(old, selected)
    promote_bundle(new, selected)
    assert selected.is_symlink() and selected.resolve() == new
    assert (old / engine_filenames(1)[0]).read_bytes() == ("old" + engine_filenames(1)[0]).encode()
    (old / engine_filenames(1)[0]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="size mismatch"):
        promote_bundle(old, selected)
    assert selected.resolve() == new


def test_promotion_preserves_an_existing_real_directory(tmp_path):
    candidate = bundle(tmp_path, "candidate")
    selected = tmp_path / "exports"
    selected.mkdir()
    (selected / "unrelated").write_text("keep")
    with pytest.raises(ValueError, match="existing"):
        promote_bundle(candidate, selected)
    assert (selected / "unrelated").read_text() == "keep"


def test_promotion_rejects_a_known_failed_qualification(tmp_path):
    candidate = bundle(tmp_path, "failed")
    path = candidate / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["qualification"] = {"status": "rejected"}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="failed qualification"):
        promote_bundle(candidate, tmp_path / "exports")
    assert not (tmp_path / "exports").exists()
