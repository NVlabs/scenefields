# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RGB conversion shared by the shared-model predictors."""

import numpy as np
import torch


def image_tensor(value, device):
    value = torch.as_tensor(
        np.asarray(value).copy() if not isinstance(value, torch.Tensor) else value, device=device
    )
    if value.ndim == 3:
        if value.shape[-1] == 3:
            value = value.permute(2, 0, 1)
        value = value.unsqueeze(0)
    if value.ndim != 4 or value.shape[1] != 3 or min(value.shape[-2:]) < 64:
        raise ValueError("Expected RGB HWC, CHW, or BCHW with height/width >=64")
    value = value.float() / 255 if value.dtype == torch.uint8 else value.float()
    if not torch.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError("Float RGB must be finite and in [0,1]")
    return value
