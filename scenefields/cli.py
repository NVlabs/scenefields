# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Commands for scene generation, image inference, and export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scenefields", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--config", required=True)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--robot-python")
    generate.add_argument("--cache")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--cache", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--dataset", required=True)
    infer = commands.add_parser("infer")
    infer.add_argument("--model", choices=("stereo", "seg"), required=True)
    infer.add_argument("--checkpoint")
    infer.add_argument("--robot")
    infer.add_argument("--left")
    infer.add_argument("--right")
    infer.add_argument("--camera")
    infer.add_argument("--dataset")
    infer.add_argument("--split", default="test")
    infer.add_argument("--rig")
    infer.add_argument("--limit", type=int)
    infer.add_argument("--output", default="inference")
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--score-threshold", type=float, default=0.5)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint")
    export.add_argument("--robot", default="yam")
    export.add_argument("--output", required=True)
    export.add_argument("--device", default="cuda")
    export.add_argument("--export-only", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "infer":
        if args.model == "seg" and not args.robot:
            parser.error("--robot is required for segmentation")
        if args.model == "stereo" and args.robot:
            parser.error("--robot applies only to segmentation")
    if args.command == "infer":
        if args.model == "seg" and args.right:
            parser.error("Segmentation accepts one RGB image; --right is for stereo")
        if args.model == "stereo" and args.left and not args.right:
            parser.error("Stereo inference needs --left and --right")
    if args.command == "generate":
        from .sdg.generate import generate

        print(
            generate(
                args.config, resume=args.resume, robot_python=args.robot_python, cache=args.cache
            )
        )
    elif args.command == "prepare":
        from .sdg.prepare import prepare

        print(prepare(args.config, args.cache))
    elif args.command == "validate":
        from .sdg.validate import validate

        report = validate(args.dataset)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    elif args.command == "infer":
        run_inference(args)
    else:
        from .neural.shared_export import main as export_models

        options = ["--output", args.output, "--device", args.device]
        if args.robot:
            options.extend(["--robot", args.robot])
        if args.checkpoint:
            options.extend(["--checkpoint", args.checkpoint])
        if args.export_only:
            options.append("--export-only")
        export_models(options)


def run_inference(args):
    import numpy as np
    from PIL import Image, ImageDraw

    from .data import Hdf5Dataset, atomic_json

    if bool(args.left) == bool(args.dataset):
        raise ValueError("Supply either --left or --dataset")
    if args.model == "stereo":
        from .neural import StereoPredictor

        predictor = StereoPredictor(args.checkpoint, device=args.device)
    else:
        from .neural import SegmentationPredictor

        predictor = SegmentationPredictor(
            args.checkpoint,
            robot=args.robot,
            device=args.device,
            score_threshold=args.score_threshold,
        )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.dataset:
        data = Hdf5Dataset(args.dataset, split=args.split, rig=args.rig)
    else:
        camera = json.loads(Path(args.camera).read_text()) if args.camera else None
        data = [
            {
                "rgb_left": np.asarray(Image.open(args.left).convert("RGB")),
                **(
                    {"rgb_right": np.asarray(Image.open(args.right).convert("RGB"))}
                    if args.right
                    else {}
                ),
                "camera": camera,
                "scene_id": 0,
                "rig_id": "image",
            }
        ]
    metrics = {"model": args.model, "records": 0}
    if args.model == "seg":
        metrics.update(objects=0, prompt_mode="unavailable")
    robot_ious = []
    stereo_error = 0.0
    stereo_pixels = 0
    for index in range(len(data)):
        if args.limit is not None and index >= args.limit:
            break
        row = data[index]
        calibration = row.get("camera")
        if "calibration/baseline_m" in row:
            calibration = {
                "K": row["calibration/K_left"],
                "baseline_m": float(row["calibration/baseline_m"]),
            }
        if args.model == "stereo":
            if "rgb_right" not in row:
                raise ValueError("Stereo inference needs a rectified right image for every record")
            prediction = predictor(row["rgb_left"], row["rgb_right"], calibration=calibration)
        else:
            prediction = predictor(row["rgb_left"])

        stem = f"{row['scene_id']:06d}_{row['rig_id']}"
        arrays = {
            k: v.detach().cpu().numpy() for k, v in prediction.items() if hasattr(v, "detach")
        }
        arrays.update(
            {
                f"mask_{k}": v.detach().cpu().numpy()
                for k, v in prediction.get("mask_probabilities", {}).items()
            }
        )
        arrays["rgb_left"] = row["rgb_left"]
        if calibration is not None:
            arrays["K"] = np.asarray(calibration["K"])
        if "calibration/T_world_from_left" in row:
            arrays["T"] = row["calibration/T_world_from_left"]
        elif calibration is not None and "T_world_from_camera_optical" in calibration:
            arrays["T"] = np.asarray(calibration["T_world_from_camera_optical"])
        for name in ("depth_m", "depth_valid"):
            if name in prediction:
                arrays[name] = prediction[name].detach().cpu().numpy()
        if "disparity" in prediction:
            if "disparity_left" in row:
                valid = row["disparity_valid"]
                error = np.abs(arrays["disparity"].squeeze() - row["disparity_left"])
                stereo_error += float(error[valid].sum())
                stereo_pixels += int(valid.sum())
        np.savez_compressed(output / (stem + ".npz"), **arrays)
        image = Image.fromarray(row["rgb_left"])
        draw = ImageDraw.Draw(image)
        h, w = row["rgb_left"].shape[:2]
        if args.model == "seg":
            for box, valid in zip(arrays["object_boxes"][0], arrays["object_valid"][0]):
                if valid:
                    draw.rectangle(tuple(box * np.array([w, h, w, h])), outline="lime", width=2)
        image.save(output / (stem + ".png"))
        if args.model == "seg" and "robot_mask_left" in row:
            predicted = arrays["mask_robot"].squeeze() >= 0.5
            truth = row["robot_mask_left"] > 0
            union = (predicted | truth).sum()
            if union:
                robot_ious.append(float((predicted & truth).sum() / union))
        metrics["records"] += 1
        if args.model == "seg":
            metrics["objects"] += int(arrays["object_valid"].sum())
    if not metrics["records"]:
        raise ValueError("Inference selection contains no records")
    if robot_ious:
        metrics["robot_mask_iou"] = float(np.mean(robot_ious))
    if stereo_pixels:
        metrics["stereo_epe_px"] = stereo_error / stereo_pixels
    atomic_json(output / "report.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
