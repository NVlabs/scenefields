# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-local cuda.core kernel cache for the mapper native helpers."""

from __future__ import annotations

from scenefields.mapper._src.native.cuda_core_backend.kernel_cache import CudaCoreKernelCache

_cache: CudaCoreKernelCache | None = None


class SceneFieldsRuntime:
    def get_cuda_core_cache(self) -> CudaCoreKernelCache:
        global _cache
        if _cache is None:
            _cache = CudaCoreKernelCache()
        return _cache


_runtime = SceneFieldsRuntime()


def get_runtime() -> SceneFieldsRuntime:
    return _runtime
