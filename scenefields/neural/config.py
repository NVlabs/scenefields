# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    input_hw: tuple[int, int] = (720, 1280)
    levels: tuple[str, ...] = ("p4", "p8", "p16")
    channels: tuple[int, ...] = (64, 128, 192)
    strides: tuple[int, ...] = (4, 8, 16)
    width: int = 64
    coarse_size: int = 14
    mask_width: int = 64
    detail_width: int = 32
    p2_source: str = "cradio64_x2"
    # Object and robot mask settings, respectively.
    detail_sizes: tuple[int, ...] = (28, 128)
    crop_expansions: tuple[float, ...] = (1.10, 1.25)

    def __post_init__(self) -> None:
        # Normalize JSON checkpoint sequences and reject unsupported topology.
        for name in (
            "input_hw",
            "levels",
            "channels",
            "strides",
            "detail_sizes",
            "crop_expansions",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.levels != ("p4", "p8", "p16") or self.channels != (64, 128, 192):
            raise ValueError("perception heads require P4/P8/P16 with C64/C128/C192")
        if self.strides != (4, 8, 16) or self.p2_source != "cradio64_x2":
            raise ValueError("unsupported backbone feature contract")
        if self.detail_sizes != (28, 128):
            raise ValueError("object detail size must be 28; robot detail size must be 128")
        if len(self.crop_expansions) != 2 or min(self.crop_expansions) < 1:
            raise ValueError("object and robot crop expansions >= 1 are required")
        if len(self.input_hw) != 2 or min(self.input_hw) < 64:
            raise ValueError("input height and width must be at least 64")
        if self.coarse_size <= 0:
            raise ValueError("coarse_size must be positive")
        for name in ("width", "mask_width", "detail_width"):
            if getattr(self, name) <= 0 or getattr(self, name) % 8:
                raise ValueError(f"{name} must be a positive multiple of 8")

    def to_dict(self) -> dict:
        return asdict(self)
