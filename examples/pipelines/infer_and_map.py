# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Infer from images or a dataset; optionally fuse calibrated depth on CUDA.

No robot sphere priors are supplied. --demo creates a tiny analytic stereo
plane for checking the workflow, not for evaluating model accuracy.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def frames(args):
    import numpy as np
    from PIL import Image

    if args.dataset:
        from scenefields.data import Hdf5Dataset

        data = Hdf5Dataset(args.dataset, split=args.split, rig=args.rig)
        if not len(data):
            raise ValueError("No records in this split/rig; choose a nonempty dataset split")
        for index in range(min(args.limit, len(data))):
            row = data[index]
            yield {
                "name": f"{row['scene_id']:06d}_{row['rig_id']}",
                "left": row["rgb_left"],
                "right": row.get("rgb_right"),
                "K": row["calibration/K_left"],
                "baseline_m": row.get("calibration/baseline_m"),
                "T": row["calibration/T_world_from_left"],
                "depth_gt": row["depth_left"],
                "depth_valid": row["depth_valid"],
            }
    elif args.demo:
        y, x = np.indices((64, 96))
        left = np.stack(((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256), -1)
        left = left.astype(np.uint8)
        right = np.zeros_like(left)
        right[:, :-5] = left[:, 5:]  # fx * baseline / z = 80 * 0.0625 / 1 = 5 pixels.
        yield {
            "name": "demo",
            "left": left,
            "right": right,
            "K": np.array([[80, 0, 47.5], [0, 80, 31.5], [0, 0, 1]], dtype=np.float32),
            "baseline_m": 0.0625,
            "T": np.eye(4, dtype=np.float32),
            "depth_gt": np.ones((64, 96), dtype=np.float32),
            "depth_valid": np.ones((64, 96), dtype=bool),
        }
    else:
        camera = json.loads(args.camera.read_text()) if args.camera else {}
        with Image.open(args.left) as image:
            left = np.array(image.convert("RGB"))
        right = None
        if args.right:
            with Image.open(args.right) as image:
                right = np.array(image.convert("RGB"))
        yield {
            "name": "image",
            "left": left,
            "right": right,
            "K": camera.get("K"),
            "baseline_m": camera.get("baseline_m"),
            "T": camera.get("T_world_from_camera_optical"),
        }


def resize_frame(frame, hw):
    """Resize images and apply the same pixel-center transform to intrinsics."""
    import numpy as np
    from PIL import Image

    if not hw or tuple(hw) == frame["left"].shape[:2]:
        return frame
    h, w = hw
    old_h, old_w = frame["left"].shape[:2]
    if frame["right"] is not None and frame["right"].shape != frame["left"].shape:
        raise ValueError("Stereo images must have identical dimensions before resizing")
    for key in ("left", "right", "depth_gt", "depth_valid"):
        if frame.get(key) is not None:
            method = (
                Image.Resampling.BILINEAR if key in {"left", "right"} else Image.Resampling.NEAREST
            )
            frame[key] = np.array(Image.fromarray(frame[key]).resize((w, h), method))
    if frame["K"] is not None:
        sx, sy = w / old_w, h / old_h
        affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        frame["K"] = affine @ np.asarray(frame["K"])
    return frame


def save_prediction(directory, frame, result):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw

    arrays = {
        key: value.detach().cpu().numpy()
        for key, value in result.items()
        if isinstance(value, torch.Tensor)
    }
    arrays.update(
        {
            f"mask_{key}": value.detach().cpu().numpy()
            for key, value in result.get("mask_probabilities", {}).items()
        }
    )
    arrays["rgb_left"] = frame["left"]
    for key in ("K", "T", "baseline_m"):
        if frame[key] is not None:
            arrays[key] = np.asarray(frame[key])
    np.savez_compressed(directory / f"{frame['name']}.npz", **arrays)
    image = Image.fromarray(frame["left"])
    draw = ImageDraw.Draw(image)
    h, w = frame["left"].shape[:2]
    if "object_boxes" in arrays:
        for box in arrays["object_boxes"][0, arrays["object_valid"][0]]:
            draw.rectangle(tuple(box * [w, h, w, h]), outline="red", width=2)
    image.save(directory / f"{frame['name']}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg-checkpoint", type=Path)
    parser.add_argument("--stereo-checkpoint", type=Path)
    parser.add_argument("--robot", help="Opt into independent object/robot segmentation")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--left", type=Path, help="RGB image; add --right for rectified stereo")
    inputs.add_argument("--dataset", type=Path, help="SceneFields HDF5 dataset directory")
    inputs.add_argument("--demo", action="store_true", help="Use a built-in 64x96 stereo plane")
    parser.add_argument("--right", type=Path)
    parser.add_argument(
        "--camera", type=Path, help="Image calibration JSON; see examples/pipelines/README.md"
    )
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--rig")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--resize", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "inference/example")
    parser.add_argument("--map", action="store_true", help="Integrate metric depth on CUDA")
    parser.add_argument(
        "--depth-source", choices=("prediction", "ground_truth"), default="prediction"
    )
    parser.add_argument(
        "--exclude-robot", action="store_true", help="Exclude predicted robot mask >= 0.5"
    )
    parser.add_argument(
        "--map-center", type=float, nargs=3, default=(0, 0, 1), metavar=("X", "Y", "Z")
    )
    args = parser.parse_args()
    if args.limit < 1 or args.cpu_threads < 1:
        parser.error("--limit and --cpu-threads must be positive")
    if args.resize and any(size < 64 or size % 8 for size in args.resize):
        parser.error("--resize dimensions must be multiples of eight and at least 64")
    if (args.right or args.camera) and not args.left:
        parser.error("--right and --camera apply to --left inputs")
    if args.map and not args.device.startswith("cuda"):
        parser.error("--map requires --device cuda (or cuda:N)")
    if args.map and args.depth_source == "ground_truth" and args.left:
        parser.error("Ground-truth depth is available only with --dataset or --demo")

    if args.exclude_robot and not args.robot:
        parser.error("--exclude-robot requires segmentation with --robot")
    if args.left and not args.right and not args.robot:
        parser.error("Supply --right for stereo or --robot for segmentation")

    import numpy as np
    import torch

    from scenefields.data import atomic_json
    from scenefields.scene import camera_intrinsics, validate_transform

    torch.set_num_threads(args.cpu_threads)
    segmentation = None
    if args.robot:
        from scenefields.neural import SegmentationPredictor

        segmentation = SegmentationPredictor(
            args.seg_checkpoint, robot=args.robot, device=args.device
        )
    stereo = None
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    mapper = None
    for frame in frames(args):
        frame = resize_frame(frame, args.resize)
        h, w = frame["left"].shape[:2]
        if frame["K"] is not None:
            frame["K"] = camera_intrinsics({"intrinsics": frame["K"]})
        calibration = None
        if (
            frame["right"] is not None
            and frame["K"] is not None
            and frame["baseline_m"] is not None
        ):
            calibration = {"K": frame["K"], "baseline_m": float(frame["baseline_m"])}
        result = segmentation(frame["left"]) if segmentation is not None else {}
        if frame["right"] is not None and args.depth_source == "prediction":
            if stereo is None:
                from scenefields.neural import StereoPredictor

                stereo = StereoPredictor(args.stereo_checkpoint, device=args.device)
            result.update(stereo(frame["left"], frame["right"], calibration=calibration))
        elif args.depth_source == "ground_truth":
            if "depth_gt" not in frame:
                raise ValueError("Ground-truth depth needs --demo or --dataset")
            depth = torch.as_tensor(frame["depth_gt"], device=args.device, dtype=torch.float32)
            valid = torch.as_tensor(frame["depth_valid"], device=args.device, dtype=torch.bool)
            result["depth_m"] = depth[None, None]
            result["depth_valid"] = (valid & torch.isfinite(depth) & (depth > 0))[None, None]
        save_prediction(output, frame, result)
        record = {
            "name": frame["name"],
            "resolution_hw": [h, w],
            "objects": int(result["object_valid"].sum()) if segmentation is not None else 0,
            "robot_prompt_available": bool(result["robot_prompt_available"].any())
            if segmentation is not None
            else False,
        }
        if args.map:
            from scenefields.mapper import CameraObservation, Mapper, MapperCfg, Pose

            if frame["T"] is None or frame["K"] is None:
                raise ValueError("Mapping needs K and T_world_from_camera_optical calibration")
            transform = validate_transform(frame["T"])
            if args.depth_source == "prediction":
                if "depth_m" not in result:
                    raise ValueError(
                        "Predicted metric depth needs rectified stereo, K, and baseline_m"
                    )
                depth = result["depth_m"][0, 0]
                valid = result["depth_valid"][0, 0]
            else:
                depth = torch.as_tensor(frame["depth_gt"], device=args.device)
                valid = torch.as_tensor(frame["depth_valid"], device=args.device)
            valid = valid & torch.isfinite(depth) & (depth > 0)
            if args.exclude_robot:
                valid = valid & (result["mask_probabilities"]["robot"][0, 0] < 0.5)
            depth = torch.where(valid, depth, 0).to(dtype=torch.float32).unsqueeze(0)
            if mapper is None:
                map_hw = (h, w)
                mapper = Mapper(
                    MapperCfg(
                        extent_meters_xyz=(1.28, 1.28, 1.28),
                        grid_center=torch.tensor(args.map_center),
                        voxel_size=0.02,
                        esdf_voxel_size=0.04,
                        truncation_distance=0.08,
                        num_cameras=1,
                        image_height=h,
                        image_width=w,
                        block_size=4,
                        device=args.device,
                    )
                )
            elif map_hw != (h, w):
                raise ValueError(
                    "Mapping needs constant image dimensions; select --rig or --resize"
                )
            intrinsics = torch.as_tensor(frame["K"], dtype=torch.float32, device=args.device)[None]
            pose = Pose.from_matrix(
                torch.as_tensor(transform, dtype=torch.float32, device=args.device)[None]
            )
            mapper.integrate(
                camera_observation=CameraObservation(
                    depth_image=depth,
                    rgb_image=torch.as_tensor(frame["left"], dtype=torch.uint8, device=args.device)[
                        None
                    ],
                    intrinsics=intrinsics,
                    pose=pose,
                    depth_to_meter=1.0,
                )
            )
            record["mapping_valid_pixels"] = int(valid.sum())
        records.append(record)
        print(json.dumps(record), flush=True)

    summary = {
        "robot": args.robot,
        "seg_architecture": segmentation.model.architecture if segmentation is not None else None,
        "stereo_architecture": stereo.model.architecture if stereo is not None else None,
        "input": (
            {"dataset": str(args.dataset.resolve()), "split": args.split, "rig": args.rig}
            if args.dataset
            else {"demo": True}
            if args.demo
            else {
                "left": str(args.left.resolve()),
                "right": str(args.right.resolve()) if args.right else None,
            }
        ),
        "records": records,
    }
    if mapper is not None:
        esdf = mapper.compute_esdf()
        mapper.save_blocks(output / "blocks.pt")
        depth, normals, valid = mapper.render(intrinsics, pose, map_hw)
        np.savez_compressed(
            output / "map.npz",
            esdf=esdf.feature_tensor.cpu().numpy(),
            esdf_dims=esdf.dims,
            esdf_pose=esdf.pose,
            esdf_voxel_size=esdf.voxel_size,
            rendered_depth=depth.cpu().numpy(),
            rendered_normals=normals.cpu().numpy(),
            rendered_valid=valid.cpu().numpy(),
        )
        summary["mapping"] = {
            "depth_source": args.depth_source,
            "exclude_robot": args.exclude_robot,
            "center_xyz_m": args.map_center,
            "tsdf_extent_xyz_m": [1.28] * 3,
            "esdf_extent_xyz_m": list(esdf.dims),
            "rendered_valid_pixels": int(valid.sum()),
        }
    atomic_json(output / "summary.json", summary)
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
