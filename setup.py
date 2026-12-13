# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep cached Python builds synchronized with the source tree."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class BuildPy(build_py):
    def run(self):
        super().run()
        # Synchronize the cached build directory with the source tree.
        staged = Path(self.build_lib) / "scenefields"
        for path in staged.rglob("*"):
            if path.is_file() and (
                path.suffix == ".pt"
                or not (ROOT / "scenefields" / path.relative_to(staged)).is_file()
            ):
                path.unlink()


setup(cmdclass={"build_py": BuildPy})
