# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable metadata for the sole shared perception bundle; no Torch import."""

import json
import os
from pathlib import Path

INPUT_HW = (720, 1280)
OBJECT_CAPACITY = 24
MODEL_NAME = "scenefields-model"
MODEL_FORMAT = "scenefields-model-v1"
BUNDLE_FORMAT = "scenefields-model-bundle-v1"
PRIOR_MODES = ("with_prior", "without_prior")
PERCEPTION_PLUGIN_LIBRARY = "libscenefields_perception.so"


def default_perception_bundle(artifact_root=None):
    if override := os.environ.get("SCENEFIELDS_BUNDLE"):
        return Path(override).expanduser().resolve()
    if artifact_root is not None:
        return Path(artifact_root) / "perception" / MODEL_NAME
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "scenefields/model"


def engine_filenames(batch=1, prior_mode=None):
    if batch not in (1, 2):
        raise ValueError("SceneFields inference supports batch 1 or 2")
    suffix = "" if batch == 1 else "_b2"
    modes = PRIOR_MODES if prior_mode is None else (prior_mode,)
    if any(mode not in PRIOR_MODES for mode in modes):
        raise ValueError("Unknown robot prior mode")
    return tuple(
        name
        for mode in modes
        for name in (
            f"shared_core_{mode}_hd720{suffix}.engine",
            f"shared_masks_{mode}_hd720{suffix}.engine",
        )
    )


def validate_perception_bundle(directory, batches=(1,)):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError("Unsupported perception bundle format; export a new bundle")
    if not isinstance(manifest.get("robot"), str) or not manifest["robot"]:
        raise ValueError("Missing robot selection")
    allowed = {n for b in (1, 2) for n in engine_filenames(b)} | {PERCEPTION_PLUGIN_LIBRARY}
    files = manifest.get("files", {})
    if set(files) - allowed:
        raise ValueError("Unexpected bundle files")
    required = {n for b in batches for n in engine_filenames(b)} | {PERCEPTION_PLUGIN_LIBRARY}
    if not required <= set(files):
        raise ValueError("Missing required perception bundle files")
    for name in required:
        record = files[name]
        path = directory / name
        size = record.get("bytes")
        if type(size) is not int or size <= 0 or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Artifact size mismatch or missing file: {path}")
    return manifest


def copy_perception_bundle(source, destination, batches=(1,)):
    import shutil

    source, destination = Path(source), Path(destination)
    manifest = validate_perception_bundle(source, batches)
    destination.mkdir(parents=True, exist_ok=False)
    files = {n for b in batches for n in engine_filenames(b)} | {PERCEPTION_PLUGIN_LIBRARY}
    for name in files:
        shutil.copy2(source / name, destination / name)
    manifest["files"] = {n: manifest["files"][n] for n in files}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return destination
