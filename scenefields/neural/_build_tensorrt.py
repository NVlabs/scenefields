# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a fixed-shape TensorRT engine from an ONNX graph."
    )
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--workspace-gib", type=float, default=8.0)
    parser.add_argument("--optimization-level", type=int, default=2)
    parser.add_argument("--plugin-library", type=Path)
    parser.add_argument("--timing-cache", type=Path)
    parser.add_argument(
        "--fp32-stereo",
        action="store_true",
        help="Protect disparity ancestors, including shared backbone, in FP32",
    )
    parser.add_argument(
        "--force-fp32-name",
        action="append",
        default=[],
        help="Keep floating-point layers whose names contain this substring in FP32.",
    )
    parser.add_argument(
        "--fp32-stability",
        action="store_true",
        help="Keep normalization, reductions, softmax and geometry arithmetic in FP32",
    )
    parser.add_argument(
        "--disable-tf32",
        action="store_true",
        help="Use full FP32 mantissas for parity checks.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        import tensorrt as trt
    except ImportError as error:
        raise RuntimeError("TensorRT Python bindings are required to build an engine") from error
    if args.workspace_gib <= 0.0:
        raise ValueError("workspace-gib must be positive")
    if not 0 <= args.optimization_level <= 5:
        raise ValueError("optimization-level must be in [0, 5]")

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    import onnx

    from scenefields.neural.trt import load_plugin

    graph = onnx.load(str(args.onnx), load_external_data=False)
    rewritten_zero_pads = []
    if args.fp32_stereo:
        # TRT10.16 Myelin can give an implicit Pad zero the wrong datatype in a
        # mixed-precision graph. Explicit constant concatenation is equivalent.
        import numpy as np
        from onnx import helper, numpy_helper

        shapes = {
            v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
            for v in [*graph.graph.input, *graph.graph.value_info]
        }
        types = {
            v.name: v.type.tensor_type.elem_type
            for v in [*graph.graph.input, *graph.graph.value_info]
        }
        constants = {v.name: numpy_helper.to_array(v) for v in graph.graph.initializer}
        rewritten = []
        for node in graph.graph.node:
            mode = next(
                (helper.get_attribute_value(a) for a in node.attribute if a.name == "mode"),
                b"constant",
            )
            shape = shapes.get(node.input[0]) if node.input else None
            pads = constants.get(node.input[1]) if len(node.input) > 1 else None
            zero = len(node.input) < 3 or (
                node.input[2] in constants and np.all(constants[node.input[2]] == 0)
            )
            if (
                node.op_type != "Pad"
                or types.get(node.input[0]) != onnx.TensorProto.FLOAT
                or mode != b"constant"
                or shape is None
                or not all(shape)
                or pads is None
                or not zero
                or np.any(pads < 0)
                or len(pads) != 2 * len(shape)
            ):
                rewritten.append(node)
                continue
            value = node.input[0]
            shape = list(shape)
            for axis in range(len(shape)):
                before, after = int(pads[axis]), int(pads[axis + len(shape)])
                if not before and not after:
                    continue
                inputs = []
                for side, count in (("before", before), ("after", after)):
                    if not count:
                        continue
                    dims = list(shape)
                    dims[axis] = count
                    name = node.name + "_" + str(axis) + "_" + side
                    graph.graph.initializer.append(
                        numpy_helper.from_array(np.zeros(dims, dtype=np.float32), name)
                    )
                    if side == "before":
                        inputs.append(name)
                    else:
                        after_name = name
                inputs.append(value)
                if after:
                    inputs.append(after_name)
                output = node.name + "_axis_" + str(axis)
                rewritten.append(
                    helper.make_node("Concat", inputs, [output], axis=axis, name=output)
                )
                shape[axis] += before + after
                value = output
            rewritten.append(
                helper.make_node("Identity", [value], list(node.output), name=node.name)
            )
            rewritten_zero_pads.append(node.name)
        del graph.graph.node[:]
        graph.graph.node.extend(rewritten)
        onnx.checker.check_model(graph)
    required_plugins = sorted(
        {n.op_type for n in graph.graph.node if n.domain not in ("", "ai.onnx")}
    )
    plugin = load_plugin(args.plugin_library) if args.plugin_library else None
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    parsed = (
        parser.parse(graph.SerializeToString())
        if args.fp32_stereo
        else parser.parse_from_file(str(args.onnx.expanduser().resolve()))
    )
    if not parsed:
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parsing failed:\n{errors}")

    # ONNX opset 20 renamed GridSample's bilinear mode to "linear".
    # TRT 10.16 parses that spelling as NEAREST without an error. Restore
    # the declared interpolation explicitly, including for portable cores.
    grid_modes = {
        node.name: next(
            (
                onnx.helper.get_attribute_value(a).decode()
                for a in node.attribute
                if a.name == "mode"
            ),
            "linear",
        )
        for node in graph.graph.node
        if node.op_type == "GridSample"
    }
    corrected_grid_samples = []
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        if layer.type == trt.LayerType.GRID_SAMPLE:
            layer.__class__ = trt.IGridSampleLayer
            mode = grid_modes.get(layer.name)
            if mode in ("linear", "bilinear"):
                layer.interpolation_mode = trt.InterpolationMode.LINEAR
                corrected_grid_samples.append(layer.name)
            elif mode == "nearest":
                layer.interpolation_mode = trt.InterpolationMode.NEAREST
            else:
                raise ValueError(f"Unsupported or unmapped GridSample mode: {layer.name}: {mode}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gib * (1 << 30)))
    config.builder_optimization_level = args.optimization_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if args.disable_tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    if args.timing_cache:
        cache = config.create_timing_cache(
            args.timing_cache.read_bytes() if args.timing_cache.exists() else b""
        )
        config.set_timing_cache(cache, False)
    if args.precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif args.precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
    protected_stereo_nodes = set()
    if args.fp32_stereo:
        producers = {name: node for node in graph.graph.node for name in node.output}

        def protect(value):
            node = producers.get(value)
            if node is None or node.name in protected_stereo_nodes:
                return
            protected_stereo_nodes.add(node.name)
            for name in node.input:
                protect(name)

        if not any(v.name == "disparity" for v in graph.graph.output):
            raise ValueError("--fp32-stereo requires a disparity output")
        protect("disparity")
    forced_fp32 = []
    if args.force_fp32_name or args.fp32_stability or args.fp32_stereo:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for index in range(network.num_layers):
            layer = network.get_layer(index)
            matched = any(part in layer.name for part in args.force_fp32_name)
            matched |= any(
                layer.name == name
                or layer.name.startswith(name + "/")
                or layer.name.startswith(name + "_")
                for name in protected_stereo_nodes
            )
            if args.fp32_stereo and layer.type == trt.LayerType.CONSTANT:
                matched = True
            if args.fp32_stability:
                matched |= layer.type in (
                    trt.LayerType.NORMALIZATION,
                    trt.LayerType.REDUCE,
                    trt.LayerType.SOFTMAX,
                    trt.LayerType.GRID_SAMPLE,
                    trt.LayerType.RESIZE,
                )
                if layer.type == trt.LayerType.UNARY:
                    layer.__class__ = trt.IUnaryLayer
                    matched |= layer.op in (
                        trt.UnaryOperation.SQRT,
                        trt.UnaryOperation.RECIP,
                        trt.UnaryOperation.EXP,
                        trt.UnaryOperation.LOG,
                    )
                if layer.type == trt.LayerType.ELEMENTWISE:
                    layer.__class__ = trt.IElementWiseLayer
                    matched |= layer.op in (
                        trt.ElementWiseOperation.DIV,
                        trt.ElementWiseOperation.POW,
                    )
            if not matched:
                continue
            if not all(
                layer.get_output(k).dtype in (trt.float32, trt.float16)
                for k in range(layer.num_outputs)
            ):
                continue
            layer.precision = trt.float32
            for k in range(layer.num_outputs):
                layer.set_output_type(k, trt.float32)
            forced_fp32.append(layer.name)
        if not forced_fp32:
            raise ValueError("No floating-point layers matched --force-fp32-name")
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build failed")

    destination = args.output.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".partial",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(bytes(engine))
        stream.flush()
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"engine={destination}")
    print(f"bytes={destination.stat().st_size}")
    if args.timing_cache:
        args.timing_cache.parent.mkdir(parents=True, exist_ok=True)
        args.timing_cache.write_bytes(bytes(config.get_timing_cache().serialize()))
    metadata = {
        "engine_bytes": destination.stat().st_size,
        "precision": args.precision,
        "tf32_enabled": not args.disable_tf32,
        "optimization_level": args.optimization_level,
        "workspace_gib": args.workspace_gib,
        "tensorrt_version": trt.__version__,
        "plugins": required_plugins,
        "plugin_library": str(plugin) if plugin else None,
        "explicit_linear_grid_samples": corrected_grid_samples,
        "forced_fp32_layers": forced_fp32,
        "fp32_stability": args.fp32_stability,
        "fp32_stereo": args.fp32_stereo,
        "protected_stereo_nodes": len(protected_stereo_nodes),
        "rewritten_zero_pads": rewritten_zero_pads,
    }
    export_metadata = args.onnx.with_suffix(".onnx.json")
    if export_metadata.exists():
        metadata["export"] = json.loads(export_metadata.read_text())
    destination.with_suffix(".engine.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
