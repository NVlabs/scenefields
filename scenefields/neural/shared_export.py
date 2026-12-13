# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export fixed prior modes of the shared core and ROI masks."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from scenefields.perception import (
    BUNDLE_FORMAT,
    INPUT_HW,
    OBJECT_CAPACITY,
    PERCEPTION_PLUGIN_LIBRARY,
    PRIOR_MODES,
    engine_filenames,
)

from . import heads
from .checkpoint import ROBOTS, default_checkpoint, load_shared_checkpoint
from .export import (
    CORE_OUTPUT_NAMES,
    MASK_OUTPUT_NAMES,
    SegmentationMasksExport,
    SegmentationMasksWithoutPriorExport,
)


def sample_rois_for_export(feature, boxes, size, mode="bilinear"):
    """Avoid TensorRT's fused two-channel prompt GridSample at image borders."""
    if int(feature.shape[1]) not in (1, 2) or mode != "bilinear":
        return original_sample_rois(feature, boxes, size, mode)
    batch, channels, height, width = map(int, feature.shape)
    count = int(boxes.shape[1])
    grid = heads.roi_grid(boxes.detach().float(), size)
    x = (grid[..., 0] + 1) * (width / 2) - 0.5
    y = (grid[..., 1] + 1) * (height / 2) - 0.5
    x0, y0 = x.floor(), y.floor()
    dx, dy = x - x0, y - y0
    flat = feature.float().reshape(batch, channels, height * width)

    def gather(ix, iy):
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        # Flatten in integer arithmetic. TensorRT can lower the preceding
        # floating-point operations to FP16: a 360x640 prior has indices up to
        # 230399, exceeding FP16's finite range and corrupting the gathered mask.
        ix = ix.clamp(0, width - 1).long()
        iy = iy.clamp(0, height - 1).long()
        index = iy * width + ix
        index = index.reshape(batch, 1, -1).expand(-1, channels, -1)
        value = flat.gather(2, index).reshape(batch, channels, count, size, size)
        return value * valid[:, None]

    sampled = (
        gather(x0, y0) * ((1 - dx) * (1 - dy))[:, None]
        + gather(x0 + 1, y0) * (dx * (1 - dy))[:, None]
        + gather(x0, y0 + 1) * ((1 - dx) * dy)[:, None]
        + gather(x0 + 1, y0 + 1) * (dx * dy)[:, None]
    )
    return sampled.permute(0, 2, 1, 3, 4)


original_sample_rois = heads.sample_rois


class CenterDenseExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, left_rgb, right_rgb, robot_sphere=None):
        return self.model.forward_export(left_rgb, right_rgb, robot_sphere)


@torch.inference_mode()
def export_graph(model, inputs, output_names, path, *, packed_roi_fusion=False):
    model.eval()
    reference = model(*inputs.values())
    if isinstance(reference, torch.Tensor):
        reference = (reference,)
    if not all(torch.isfinite(t).all() for t in reference):
        raise ValueError(f"Nonfinite reference outputs: {path}")
    np.savez_compressed(
        path.with_suffix(".npz"),
        **{"input_" + k: v.cpu().numpy() for k, v in inputs.items()},
        **{"output_" + k: v.cpu().numpy() for k, v in zip(output_names, reference, strict=True)},
    )
    original_rois = heads.sample_rois
    heads.sample_rois = original_rois if packed_roi_fusion else sample_rois_for_export
    try:
        torch.onnx.export(
            model,
            tuple(inputs.values()),
            str(path),
            input_names=list(inputs),
            output_names=output_names,
            opset_version=20,
            dynamo=True,
            external_data=False,
            # The optimizer can emit dangling Clip inputs in the ROI sampler.
            optimize=False,
        )
    finally:
        heads.sample_rois = original_rois
    # TensorRT requires reduction axes as initializers. Fold only constants;
    # full graph optimization can emit dangling Clip inputs in ROI sampling.
    import onnx
    from onnxscript import optimizer

    graph = onnx.load(path)
    optimizer.fold_constants(graph)
    optimizer.remove_unused_nodes(graph)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    return reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--robot", choices=ROBOTS, default="yam")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plugin-library", type=Path)
    parser.add_argument("--batches", type=int, choices=(1, 2), nargs="+", default=(1,))
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default=None)
    parser.add_argument(
        "--mask-precision",
        choices=("fp32", "fp16", "bf16"),
        default=None,
        help="Mask precision; defaults to the core precision",
    )
    parser.add_argument(
        "--without-prior-precision",
        choices=("fp32", "fp16", "bf16"),
        default=None,
        help="Override both engines in the image-only calibration variant",
    )
    parser.add_argument(
        "--fp32-stability",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Protect sensitive arithmetic when building FP16 engines",
    )
    parser.add_argument(
        "--fp32-stereo",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep the shared backbone and disparity path in FP32",
    )
    parser.add_argument("--input-hw", type=int, nargs=2, default=INPUT_HW)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--stereo-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--head-fusion", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args(argv)
    if args.build_only and args.export_only:
        parser.error("Choose --export-only or --build-only")
    if tuple(args.input_hw) != INPUT_HW:
        parser.error("The runtime bundle requires 720x1280 inputs")
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261110)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest_path = out / "manifest.json"
    build_path = out / "build.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("format") != BUNDLE_FORMAT:
            raise ValueError("Output contains an incompatible bundle; use a new directory")
    if not args.build_only:
        checkpoint = args.checkpoint or default_checkpoint()
        model, _ = load_shared_checkpoint(checkpoint, robot=args.robot, device=args.device)
        hw = tuple(args.input_hw)
        manifest = dict(
            format=BUNDLE_FORMAT,
            robot=args.robot,
            files={},
        )
        build_config = dict(
            fp32_stability=args.fp32_stability,
            fp32_stereo=args.fp32_stereo,
            precision_by_mode={
                "with_prior": dict(
                    core=args.precision or "fp16",
                    masks=args.mask_precision or args.precision or "fp16",
                ),
                "without_prior": dict(
                    core=args.without_prior_precision or args.precision or "fp16",
                    masks=args.without_prior_precision
                    or args.mask_precision
                    or args.precision
                    or "fp16",
                ),
            },
        )
        for batch in sorted(set(args.batches)):
            for prior_mode in PRIOR_MODES:
                core_name, masks_name = engine_filenames(batch=batch, prior_mode=prior_mode)
                rgb = torch.rand(batch, 3, *hw, device=args.device)
                sphere = torch.zeros(batch, hw[0] // 2, hw[1] // 2, device=args.device)
                sphere[:, 20:80, 40:110] = 1
                inputs = dict(left_rgb=rgb, right_rgb=torch.roll(rgb, -8, -1))
                if prior_mode == "with_prior":
                    inputs["robot_sphere"] = sphere
                output_names = ["disparity", *CORE_OUTPUT_NAMES]
                dense_export = args.head_fusion
                if dense_export and prior_mode == "without_prior":
                    output_names += ["robot_quality_dense", "robot_boxes_dense"]
                core = export_graph(
                    CenterDenseExport(model) if dense_export else model,
                    inputs,
                    output_names,
                    out / Path(core_name).with_suffix(".onnx"),
                )
                boxes = rgb.new_tensor([0.2, 0.2, 0.7, 0.7])[None, None].repeat(
                    batch, OBJECT_CAPACITY, 1
                )
                mask_inputs = dict(zip(CORE_OUTPUT_NAMES[:3], core[1:4]))
                mask_inputs.update(
                    robot_sphere=sphere, object_boxes=boxes, robot_box=core[6], mask_p8=core[8]
                )
                if prior_mode == "without_prior":
                    del mask_inputs["robot_sphere"]
                export_graph(
                    SegmentationMasksExport(model)
                    if prior_mode == "with_prior"
                    else SegmentationMasksWithoutPriorExport(model),
                    mask_inputs,
                    list(MASK_OUTPUT_NAMES),
                    out / Path(masks_name).with_suffix(".onnx"),
                    packed_roi_fusion=args.head_fusion,
                )
                import onnx

                from .onnx_stereo import optimize_stereo

                path = out / Path(core_name).with_suffix(".onnx")
                graph = onnx.load(path)
                stereo_fusion = seg_fusion = dict(enabled=False)
                if args.stereo_fusion:
                    graph, stereo_fusion = optimize_stereo(graph, layouts=True, lookup=True)
                if args.head_fusion:
                    from .onnx_centernet import optimize_centernet, optimize_packed_rois

                    graph, seg_fusion = optimize_centernet(
                        graph, input_hw=hw, with_prior=prior_mode == "with_prior"
                    )
                    mask_path = out / Path(masks_name).with_suffix(".onnx")
                    mask_graph, roi_fusion = optimize_packed_rois(onnx.load(mask_path))
                    onnx.save(mask_graph, mask_path)
                    mask_path.with_suffix(".onnx.json").write_text(
                        json.dumps(roi_fusion, indent=2) + "\n"
                    )
                onnx.save(graph, path)
                path.with_suffix(".onnx.json").write_text(
                    json.dumps(dict(stereo=stereo_fusion, segmentation=seg_fusion), indent=2) + "\n"
                )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        build_path.write_text(json.dumps(build_config, indent=2) + "\n")
    if not args.export_only:
        manifest = json.loads(manifest_path.read_text())
        build_config = json.loads(build_path.read_text())
        for policy in build_config["precision_by_mode"].values():
            if args.precision is not None:
                policy["core"] = args.precision
                policy["masks"] = args.mask_precision or args.precision
            elif args.mask_precision is not None:
                policy["masks"] = args.mask_precision
        if args.without_prior_precision is not None:
            build_config["precision_by_mode"]["without_prior"] = dict(
                core=args.without_prior_precision, masks=args.without_prior_precision
            )
        build_config["fp32_stability"] = args.fp32_stability
        build_config["fp32_stereo"] = args.fp32_stereo
        build_path.write_text(json.dumps(build_config, indent=2) + "\n")
        library = args.plugin_library or out / PERCEPTION_PLUGIN_LIBRARY
        if not library.is_file():
            parser.error("Build cpp_runtime/neural/plugins/segmentation and pass --plugin-library")
        bundled = out / PERCEPTION_PLUGIN_LIBRARY
        if library.resolve() != bundled.resolve():
            shutil.copy2(library, bundled)
        manifest["files"][bundled.name] = dict(bytes=bundled.stat().st_size)
        for batch in sorted(set(args.batches)):
            for prior_mode in PRIOR_MODES:
                for name in engine_filenames(batch=batch, prior_mode=prior_mode):
                    engine = out / name
                    policy = build_config["precision_by_mode"][prior_mode]
                    precision = policy["masks" if name.startswith("shared_masks") else "core"]
                    stability_args = (
                        ["--fp32-stability"]
                        if precision == "fp16" and build_config["fp32_stability"]
                        else []
                    )
                    if (
                        precision == "fp16"
                        and name.startswith("shared_core")
                        and build_config["fp32_stereo"]
                    ):
                        stability_args.append("--fp32-stereo")
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "scenefields.neural._build_tensorrt",
                            "--onnx",
                            str(engine.with_suffix(".onnx")),
                            "--output",
                            str(engine),
                            "--precision",
                            precision,
                            "--disable-tf32",
                            "--optimization-level",
                            "2",
                            "--plugin-library",
                            str(bundled),
                            *stability_args,
                        ],
                        check=True,
                    )
                    manifest["files"][name] = dict(
                        bytes=engine.stat().st_size,
                    )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest_path, flush=True)


if __name__ == "__main__":
    main()
