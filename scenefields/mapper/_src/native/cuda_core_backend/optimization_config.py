# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Configuration for mapper pose-refinement kernel compilation."""

# Standard Library
from pathlib import Path
from typing import List

# SceneFields
from scenefields.mapper._src.native.cuda_core_backend.kernel_config import CudaCoreKernelCfg


class OptimizationKernelCfg(CudaCoreKernelCfg):
    """Configuration for optimization kernel compilation."""

    def __init__(self):
        """Initialize optimization kernel paths and compiler settings."""
        super().__init__("optimization")

    def get_kernel_files(self, kernel_type: str) -> List[str]:
        """Get kernel source files for a given kernel type.

        Args:
            kernel_type: Only ``pose_refiner_lm`` is supported here.

        Returns:
            List of kernel filenames
        """
        if kernel_type == "pose_refiner_lm":
            return ["pose_refiner/pose_refiner_lm_kernel.cuh"]
        return []

    def get_include_dirs(self) -> List[Path]:
        """Get include directories for kernel compilation."""
        # Get base include dirs and add optimization-specific ones
        base_dirs = self.get_base_include_dirs()
        optimization_dirs = [self.kernel_dir, self.kernel_dir / "pose_refiner"]
        return base_dirs + optimization_dirs
