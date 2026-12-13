# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the PyTorch ZIP container without loading tensors or unpickling."""

from zipfile import BadZipFile, ZipFile


def validate_checkpoint_archive(path):
    """Let the ZIP reader check record integrity; this does not establish provenance."""
    try:
        with ZipFile(path) as archive:
            names = set(archive.namelist())
            roots = {name.rsplit("/", 1)[0] for name in names if name.endswith("/data.pkl")}
            if len(roots) != 1 or next(iter(roots)) + "/version" not in names:
                raise ValueError("Expected a PyTorch checkpoint ZIP archive")
            if bad := archive.testzip():
                raise ValueError(f"Invalid checkpoint archive record: {bad}")
    except (BadZipFile, RuntimeError, EOFError) as error:
        raise ValueError(f"Invalid checkpoint archive: {error}") from error
