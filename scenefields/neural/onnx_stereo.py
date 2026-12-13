# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional C64/G8/D48 stereo fusions for the fixed two-update inference graph."""

import copy

import onnx
from onnx import helper

PLUGIN_NAMES = ("SceneFieldsStereoDirectLayoutsC64", "SceneFieldsStereoGeometryLookupTiled")


def optimize_stereo(source, *, layouts=True, lookup=True):
    """Replace selected correlation/sampling DAGs without changing learned tensors."""

    def require(condition, message):
        if not condition:
            raise ValueError(f"Unsupported stereo fusion graph: {message}")

    require(layouts or lookup, "select at least one fusion")
    model = copy.deepcopy(source)
    nodes = list(model.graph.node)
    require(
        all(n.name for n in nodes) and len({n.name for n in nodes}) == len(nodes),
        "node names must be unique",
    )
    producer = {o: n for n in nodes for o in n.output}
    shapes = {
        v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }
    matching = [
        n
        for n in nodes
        if n.op_type == "Einsum"
        and len(n.input) == 2
        and len(shapes.get(n.input[0], ())) == 4
        and shapes[n.input[0]][1] == 64
    ]
    require(len(matching) == 1, "expected one C64 horizontal correlation")
    left, right = matching[0].input
    shape = shapes[left]
    batch, _, height, width = shape
    require(
        shape == shapes[right] and min(batch, height, width) > 0 and width % 2 == 0,
        "fixed matching feature grids with even width required",
    )
    pixels = batch * height * width
    grids = [n for n in nodes if n.op_type == "GridSample"]
    require(len(grids) == 8, "expected four samples for each of two refinements")
    volumes = [n.input[0] for n in grids[:4]]
    require(
        [shapes.get(x) for x in volumes]
        == [
            (pixels, 8, 1, 48),
            (pixels, 1, 1, width),
            (pixels, 8, 1, 24),
            (pixels, 1, 1, width // 2),
        ],
        "unexpected volume layouts",
    )
    require([n.input[0] for n in grids[4:]] == volumes, "refinements must share volumes")
    for node in grids:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        require(
            attrs.get("align_corners") == 1
            and attrs.get("mode") in (b"linear", b"bilinear")
            and attrs.get("padding_mode", b"zeros") == b"zeros",
            "sampling semantics differ",
        )

    def inputs_to(weight):
        return [
            n.input[0]
            for n in nodes
            if n.op_type == "Conv" and any(x.endswith(weight) for x in n.input)
        ]

    first = inputs_to("stereo.filter.encoders.0.0.mixer.spatial.weight")
    require(len(first) == 1 and producer[first[0]].op_type == "Split", "missing cost consumer")
    cost = producer[first[0]].input[0]
    require(
        shapes.get(cost) == (batch, 48, height, width) and producer[cost].op_type == "Concat",
        "unexpected initial cost",
    )
    corr = inputs_to("refiner.update.geometry.0.weight")
    disp = inputs_to("refiner.update.displacement.0.weight")
    require(len(corr) == len(disp) == 2, "exactly two recurrent updates required")
    require(all(shapes.get(d) == (batch, 1, height, width) for d in disp), "disparity grid differs")
    replacements = []
    if layouts:
        replacements.append(
            helper.make_node(
                PLUGIN_NAMES[0],
                [left, right],
                [cost, volumes[0], volumes[2]],
                name=PLUGIN_NAMES[0],
                domain="trt.plugins",
                plugin_version="1",
                plugin_namespace="",
            )
        )
    if lookup:
        for i, (c, d) in enumerate(zip(corr, disp)):
            replacements.append(
                helper.make_node(
                    PLUGIN_NAMES[1],
                    [*volumes, d],
                    [c],
                    name=f"{PLUGIN_NAMES[1]}_{i}",
                    domain="trt.plugins",
                    plugin_version="1",
                    plugin_namespace="",
                )
            )
    producer.update({o: n for n in replacements for o in n.output})
    kept, visited = [], set()

    def visit(tensor):
        n = producer.get(tensor)
        if n is None or n.name in visited:
            return
        visited.add(n.name)
        for x in n.input:
            visit(x)
        kept.append(n)

    for v in model.graph.output:
        visit(v.name)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    # Keep all initializers byte-identical, including folded learned tensors.
    require(
        [x.SerializeToString() for x in model.graph.initializer]
        == [x.SerializeToString() for x in source.graph.initializer],
        "initializers changed",
    )
    model.opset_import.append(helper.make_opsetid("trt.plugins", 1))
    onnx.checker.check_model(model)
    return model, {
        "optimization": "c64_direct_layouts_tiled_lookup_v1",
        "source_bytes": len(source.SerializeToString()),
        "plugin_names": sorted({n.op_type for n in replacements}),
        "plugin_version": "1",
        "refinements": 2,
        "feature_shape": shape,
        "layouts": layouts,
        "lookup": lookup,
        "unchanged_initializers": len(model.graph.initializer),
        "nodes_before": len(nodes),
        "nodes_after": len(kept),
    }
