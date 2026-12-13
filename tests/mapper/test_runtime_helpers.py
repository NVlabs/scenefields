# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mapper graph, kernel-cache, and Warp specialization regressions."""

from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from scenefields.mapper._src.util.cuda_graph_util import GraphExecutor
from scenefields.mapper._src.util.warp import warp_constant_suffix, warp_func, warp_kernel


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_constant_suffix_preserves_kernel_specializations(device: str, tmp_path: Path) -> None:
    """Long configuration names compile and keep separate constants on each backend."""
    wp.init()
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")

    def make_kernel(value: float) -> wp.Kernel:
        suffix = warp_constant_suffix(value, tuple(range(64)), (0.1, -1.0, 1.0e-8))
        constant = wp.constant(value)

        @warp_func(f"constant_suffix_function_{suffix}")
        def specialized_value() -> float:
            return constant

        @warp_kernel(f"constant_suffix_specialization_{suffix}", enable_backward=False)
        def specialized_kernel(output: wp.array(dtype=wp.float32)) -> None:
            output[wp.tid()] = specialized_value()

        return specialized_kernel

    output = wp.zeros(4, dtype=wp.float32, device=device)
    first = make_kernel(2.0)
    second = make_kernel(3.0)
    for kernel, value in [(first, 2.0), (second, 3.0), (first, 2.0)]:
        wp.launch(kernel, dim=4, inputs=[output], device=device)
        np.testing.assert_array_equal(output.numpy(), np.full(4, value, dtype=np.float32))
    if device.startswith("cuda"):
        with wp.ScopedCapture(device=device) as capture:
            wp.launch(first, dim=4, inputs=[output], device=device)
        wp.launch(second, dim=4, inputs=[output], device=device)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(output.numpy(), np.full(4, 2.0, dtype=np.float32))
        wp.compile_aot_module(
            first.module,
            device="cuda",
            arch=wp.get_device(device).arch,
            module_dir=str(tmp_path),
            use_ptx=False,
            strip_hash=True,
        )
        assert list(tmp_path.glob("*.cubin"))


def test_graph_replay_does_not_retain_request_gradients() -> None:
    """Fresh gradient-bearing requests do not accumulate through graph staging."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    def gradient(value: torch.Tensor) -> torch.Tensor:
        value = value.detach().requires_grad_(True)
        return torch.autograd.grad(value.square().sum(), value)[0]

    def request(value: float) -> torch.Tensor:
        return torch.full((256, 64), value, device="cuda", requires_grad=True)

    executor = GraphExecutor(gradient, device="cuda:0", clone_outputs=False)
    try:
        executor.warmup(request(0.0))
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        for value in range(1, 33):
            current = request(float(value))
            result = executor(current)
            torch.testing.assert_close(result, torch.full_like(result, 2.0 * value))
            del current, result
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() - baseline <= 256 * 64 * 4
    finally:
        executor.reset()


def test_direct_execution_preserves_request_gradients() -> None:
    """The graph staging fix does not disable autograd in direct execution."""
    executor = GraphExecutor(lambda value: value.square().sum(), device="cpu", use_cuda_graph=False)
    try:
        for value in (1.0, 2.0):
            request = torch.full((4,), value, requires_grad=True)
            executor(request).backward()
            torch.testing.assert_close(request.grad, torch.full_like(request, 2.0 * value))
    finally:
        executor.reset()


def test_kernel_cache_distinguishes_sources_and_flag_boundaries(tmp_path: Path) -> None:
    """Different source boundaries and compile options cannot reuse an unrelated kernel."""
    from scenefields.mapper._src.native.cuda_core_backend.kernel_cache import CudaCoreKernelCache

    sources = [tmp_path / name for name in ("first.cuh", "second.cuh")]
    sources[0].write_text("ab")
    sources[1].write_text("c")
    cache = CudaCoreKernelCache()
    first = cache.get_kernel_key(sources, "kernel", ["ab_cd", "ef"])
    assert first != cache.get_kernel_key(sources, "kernel", ["ab", "cd_ef"])
    sources[0].write_text("a")
    sources[1].write_text("bc")
    assert first != cache.get_kernel_key(sources, "kernel", ["ab_cd", "ef"])


def test_observation_helpers_do_not_profile_by_default() -> None:
    """Default camera/LiDAR copies and clones omit profiler annotations."""
    from scenefields.mapper._src.types.camera import CameraObservation
    from scenefields.mapper._src.types.lidar import LidarObservation

    camera = CameraObservation(depth_image=torch.ones((1, 2, 2)))
    lidar = LidarObservation(range_image=torch.ones((1, 2, 2)))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        camera.copy_(camera.clone())
        lidar.copy_(lidar.clone())
    keys = {event.key for event in profile.key_averages()}
    assert not keys & {"camera/copy_", "camera/clone", "lidar/copy_", "lidar/clone"}
