# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional feature-example dependencies must check consent before caching code."""

from unittest.mock import Mock

import pytest

generation = pytest.importorskip("transformers.generation.utils")


@pytest.mark.parametrize("trust_remote_code", [False, None])
def test_custom_generation_checks_consent_before_download(monkeypatch, trust_remote_code):
    download = Mock(side_effect=AssertionError("Custom code fetched before consent"))
    prompt = Mock(return_value="n")
    monkeypatch.setattr(generation, "get_cached_module_file", download)
    monkeypatch.setattr(generation, "has_file", Mock(return_value=True), raising=False)
    monkeypatch.setattr("builtins.input", prompt)

    with pytest.raises(ValueError, match="trust_remote_code=True"):
        generation.GenerationMixin().load_custom_generate(
            "security-regression/untrusted-model", trust_remote_code=trust_remote_code
        )

    download.assert_not_called()
    if trust_remote_code is None:
        prompt.assert_called_once()
    else:
        prompt.assert_not_called()
