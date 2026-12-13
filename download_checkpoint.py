#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download the SceneFields checkpoint and validate its size and archive."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from scenefields._checkpoint_archive import validate_checkpoint_archive
from scenefields.perception import MODEL_NAME

ROOT = Path(__file__).resolve().parent


def verified(path, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    try:
        validate_checkpoint_archive(path)
    except ValueError:
        return False
    return True


def download_checkpoint(url, output, *, size, force=False):
    """Install only a complete, verified download; preserve the destination on failure."""
    output = Path(output).expanduser().absolute()
    if verified(output, size):
        return output
    if output.exists() and not force:
        raise ValueError(f"Existing file failed verification: {output}. Use --force to replace it.")
    if not url.startswith(("https://", "http://")):
        raise ValueError("Supply an HTTP(S) download URL")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=f".{output.name}.", suffix=".partial", delete=False
        ) as stream:
            temporary = Path(stream.name)
            with urlopen(url, timeout=60) as response:
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > size:
                        raise ValueError("Download exceeds the expected checkpoint size")
                    stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        if not verified(temporary, size):
            raise ValueError("Invalid checkpoint size or archive; destination was not replaced")
        temporary.replace(output)
        return output
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Override the default Hugging Face checkpoint URL")
    parser.add_argument("--output", type=Path, help="Override the repository checkpoint location")
    parser.add_argument(
        "--force", action="store_true", help="Replace an invalid existing checkpoint"
    )
    args = parser.parse_args(argv)
    spec = json.loads((ROOT / "checkpoints/manifest.json").read_text())[MODEL_NAME]
    try:
        output = download_checkpoint(
            args.url if args.url is not None else spec["url"],
            args.output if args.output is not None else ROOT / spec["path"],
            size=spec["bytes"],
            force=args.force,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Checkpoint download failed: {error}\n")
    print(f"Verified checkpoint: {output}")


if __name__ == "__main__":
    main()
