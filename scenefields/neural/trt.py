# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent TensorRT buffers for validation tools.

The camera runtime is C++; these PyTorch-backed helpers are for tools and tests.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

_PLUGIN_HANDLES: dict[Path, ctypes.CDLL] = {}


def load_plugin(path: str | Path) -> Path:
    """Load an explicitly supplied consumer plugin, retaining its handle."""
    path = Path(path).expanduser().resolve()
    if path not in _PLUGIN_HANDLES:
        _PLUGIN_HANDLES[path] = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    return path


def tensor_dtype(dtype: object) -> torch.dtype:
    import tensorrt as trt

    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.bfloat16: torch.bfloat16,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
        trt.int8: torch.int8,
        trt.bool: torch.bool,
    }
    if dtype not in mapping:
        raise TypeError(f"unsupported TensorRT dtype: {dtype}")
    return mapping[dtype]


class TensorRTEngine:
    """One fixed-shape context; shared input tensors stay alive with the engine."""

    def __init__(
        self,
        path: str | Path,
        shared: dict[str, torch.Tensor] | None = None,
        *,
        device: str | torch.device = "cuda",
        plugin_library: str | Path | None = None,
    ):
        import tensorrt as trt

        self.path = Path(path).expanduser().resolve()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("TensorRT requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if plugin_library is None:
            from scenefields.perception import PERCEPTION_PLUGIN_LIBRARY

            bundled_plugin = self.path.parent / PERCEPTION_PLUGIN_LIBRARY
            if bundled_plugin.is_file():
                plugin_library = bundled_plugin
        if plugin_library is not None:
            load_plugin(plugin_library)
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        with torch.cuda.device(self.device):
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
            if self.engine is None:
                raise RuntimeError(
                    f"Cannot deserialize {self.path}; verify GPU/TRT version and plugin library"
                )
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"Cannot create execution context for {self.path}")
            self.inputs: dict[str, torch.Tensor] = {}
            self.outputs: dict[str, torch.Tensor] = {}
            shared = {} if shared is None else shared
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(d <= 0 for d in shape):
                    raise ValueError(
                        f"Fixed positive tensor dimensions required: {name} {shape}"
                    )
                dtype = tensor_dtype(self.engine.get_tensor_dtype(name))
                is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                tensor = shared.get(name) if is_input else None
                if tensor is None:
                    tensor = torch.zeros(shape, dtype=dtype, device=self.device)
                if (
                    tuple(tensor.shape) != shape
                    or tensor.dtype != dtype
                    or tensor.device != self.device
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"Input {name} must be contiguous {dtype} {shape} on {self.device}"
                    )
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"Cannot bind {name}")
                (self.inputs if is_input else self.outputs)[name] = tensor
                if is_input:
                    shared[name] = tensor

    def enqueue(self, stream: torch.cuda.Stream) -> None:
        if stream.device != self.device:
            raise ValueError("Engine and stream must use the same CUDA device")
        if not self.context.execute_async_v3(stream_handle=stream.cuda_stream):
            raise RuntimeError(f"TensorRT enqueue failed: {self.path}")
