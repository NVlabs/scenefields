# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify complete TensorRT bundles and select one with an atomic symlink."""

from __future__ import annotations

import os
import uuid
from pathlib import Path


def verify_bundle(directory: str | Path) -> dict:
    from scenefields.perception import validate_perception_bundle

    return validate_perception_bundle(directory, batches=(1,))


def promote_bundle(directory: str | Path, destination: str | Path) -> Path:
    """Select a verified bundle; retain the previous bundle on disk for rollback."""
    directory = Path(directory).expanduser().resolve()
    manifest = verify_bundle(directory)
    if manifest.get("qualification", {}).get("status") == "rejected":
        raise ValueError("Refusing to promote a bundle that failed qualification")
    destination = Path(destination).expanduser().absolute()
    if destination.exists() and not destination.is_symlink():
        raise ValueError(
            f"Refusing to replace an existing directory/file: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
    try:
        temporary.symlink_to(
            os.path.relpath(directory, destination.parent), target_is_directory=True
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
