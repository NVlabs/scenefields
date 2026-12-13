# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint transfers validate size and archive records before replacement."""

import io
import json
from zipfile import ZipFile

import pytest

import download_checkpoint as downloader


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("checkpoint/data.pkl", b"fixture metadata")
        archive.writestr("checkpoint/version", b"3\n")
        archive.writestr("checkpoint/data/0", b"checkpoint test payload")
    data = stream.getvalue()
    monkeypatch.setattr(downloader, "urlopen", lambda *a, **kw: io.BytesIO(data))
    return tmp_path / "weights/model.pt", {"size": len(data)}, data


def test_verified_download_and_cached_reuse(transfer, monkeypatch):
    output, spec, data = transfer
    assert downloader.download_checkpoint("https://example.test/model.pt", output, **spec) == output
    assert output.read_bytes() == data
    monkeypatch.setattr(
        downloader, "urlopen", lambda *a, **kw: pytest.fail("Cache hit used network")
    )
    downloader.download_checkpoint("https://example.test/model.pt", output, **spec)
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("damage", ["short", "same_size", "large", "archive_record"])
def test_corruption_preserves_existing_file_and_removes_partial(transfer, monkeypatch, damage):
    output, spec, data = transfer
    if damage == "archive_record":
        index = data.index(b"checkpoint test payload")
        payload = data[:index] + b"x" + data[index + 1 :]
    else:
        payload = {"short": b"short", "same_size": b"x" * len(data), "large": data * 2}[damage]
    output.parent.mkdir()
    output.write_bytes(b"existing weights")
    monkeypatch.setattr(downloader, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    with pytest.raises(ValueError):
        downloader.download_checkpoint("https://example.test/model.pt", output, force=True, **spec)
    assert output.read_bytes() == b"existing weights"
    assert list(output.parent.iterdir()) == [output]


def test_requires_force_to_replace_invalid_existing_file(transfer):
    output, spec, data = transfer
    output.parent.mkdir()
    output.write_bytes(b"old")
    with pytest.raises(ValueError, match="--force"):
        downloader.download_checkpoint("https://example.test/model.pt", output, **spec)
    downloader.download_checkpoint("https://example.test/model.pt", output, force=True, **spec)
    assert output.read_bytes() == data


def test_network_failure_leaves_no_partial_file(transfer, monkeypatch):
    output, spec, _ = transfer

    def fail(*args, **kwargs):
        raise OSError("interrupted transfer")

    monkeypatch.setattr(downloader, "urlopen", fail)
    with pytest.raises(OSError, match="interrupted"):
        downloader.download_checkpoint("https://example.test/model.pt", output, **spec)
    assert not output.exists()
    assert not list(output.parent.iterdir())


@pytest.mark.parametrize("override", [None, "https://example.test/model.pt"])
def test_cli_downloads_from_hugging_face_unless_overridden(transfer, monkeypatch, override):
    output, spec, data = transfer
    manifest = {"scenefields-model": {"path": "weights/model.pt", "bytes": len(data)}}
    manifest["scenefields-model"]["url"] = (
        "https://huggingface.co/nvidia/scenefields/resolve/main/scenefields-model.pt"
    )
    root = output.parents[1]
    (root / "checkpoints").mkdir()
    (root / "checkpoints/manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(downloader, "ROOT", root)
    urls = []

    def fetch(url, **kwargs):
        urls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(downloader, "urlopen", fetch)
    downloader.main([] if override is None else ["--url", override])
    assert urls == [override or manifest["scenefields-model"]["url"]]
    assert output.read_bytes() == data
