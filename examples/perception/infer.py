# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run shared stereo and object/robot perception on a rectified RGB pair."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--robot", default="yam")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--camera", type=Path, help="JSON with K and baseline_m for metric depth")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("inference/perception/predictions.npz"))
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")

    import numpy as np
    import torch
    from PIL import Image

    from scenefields.neural import SharedPredictor

    torch.set_num_threads(args.cpu_threads)
    with Image.open(args.left) as image:
        left = np.array(image.convert("RGB"))
    with Image.open(args.right) as image:
        right = np.array(image.convert("RGB"))
    calibration = json.loads(args.camera.read_text()) if args.camera else None
    predict = SharedPredictor(args.checkpoint, robot=args.robot, device=args.device)
    result = predict(left, right, calibration=calibration)
    arrays = {
        name: value.cpu().numpy()
        for name, value in result.items()
        if isinstance(value, torch.Tensor)
    }
    arrays.update(
        {f"mask_{name}": value.cpu().numpy() for name, value in result["mask_probabilities"].items()}
    )
    arrays["rgb_left"] = left
    if calibration is not None:
        arrays["K"] = np.asarray(calibration["K"])
        arrays["baseline_m"] = np.asarray(calibration["baseline_m"])
        if "T_world_from_camera_optical" in calibration:
            arrays["T"] = np.asarray(calibration["T_world_from_camera_optical"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
