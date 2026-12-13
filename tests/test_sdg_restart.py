# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from importlib import import_module

import h5py
import pytest

from scenefields.sdg.isaac import ANNOTATION_FAILURE_EXIT_CODE

generate = import_module("scenefields.sdg.generate")


def test_persistent_annotation_error_resets_worker_and_resumes_committed_data(
    monkeypatch, tmp_path
):
    shards = tmp_path / "shards"
    shards.mkdir()
    path = shards / "scenes_000000.h5.partial"
    with h5py.File(path, "w") as stream:
        stream.attrs["valid_scenes"] = 2
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            with h5py.File(path, "r+") as stream:
                stream.attrs["valid_scenes"] = 3
            return subprocess.CompletedProcess(command, ANNOTATION_FAILURE_EXIT_CODE)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(generate.subprocess, "run", run)
    generate._render_with_restarts(["worker", "--resume"], {}, tmp_path, 2)
    assert calls == [["worker", "--resume"], ["worker", "--resume"]]
    with h5py.File(path, "r") as stream:
        assert stream.attrs["valid_scenes"] == 3


def test_other_worker_errors_fail_immediately(monkeypatch, tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(generate.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        generate._render_with_restarts(["worker"], {}, tmp_path, 0)
    assert len(calls) == 1


def test_three_annotation_failures_without_progress_stop_retrying(monkeypatch, tmp_path):
    (tmp_path / "shards").mkdir()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, ANNOTATION_FAILURE_EXIT_CODE)

    monkeypatch.setattr(generate.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        generate._render_with_restarts(["worker"], {}, tmp_path, 0)
    assert len(calls) == 3
