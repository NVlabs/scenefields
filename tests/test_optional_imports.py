# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SceneFields imports independently without the external viewer or GPU libraries."""
import subprocess
import sys
from pathlib import Path


def test_independent_optional_imports():
    root = Path(__file__).resolve().parents[1]
    code = f'''
import sys
sys.path.insert(0, {str(root)!r})
import scenefields
import scenefields.cli
import scenefields.sdg
import scenefields.neural
for name in ('robot_viz', 'torch', 'warp', 'isaacsim', 'curobo'):
    assert name not in sys.modules, name
'''
    subprocess.run([sys.executable, '-I', '-S', '-c', code], check=True)
