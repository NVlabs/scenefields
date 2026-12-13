# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional model imports must not activate unrelated networks or dependencies."""

import subprocess
import sys
from pathlib import Path


def isolated(code):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0,{str(root)!r});\n" + code],
        check=True,
    )


def test_neural_namespace_is_lightweight():
    isolated("""import scenefields.neural
assert 'torch' not in sys.modules
assert 'scenefields.neural.checkpoint' not in sys.modules
assert not hasattr(scenefields.neural, 'Predictor')
""")


def test_shared_model_does_not_import_training():
    isolated("""from scenefields.neural import SharedModel
assert 'scenefields.neural.training' not in sys.modules
""")


def test_task_views_load_shared_weights():
    isolated("""from scenefields.neural import SegmentationPredictor, StereoPredictor
from scenefields.neural.shared import SharedModel
assert isinstance(SegmentationPredictor(robot='yam').model,SharedModel)
assert StereoPredictor().model.architecture=='scenefields-stereo-hidden64-iter2-v1'
""")
