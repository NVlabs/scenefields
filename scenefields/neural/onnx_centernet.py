# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checked, weight-preserving CenterNet decode and packed ROI graph substitutions."""

import copy
from collections import deque

from onnx import helper


def _attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _shapes(graph):
    return {
        v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        for v in (*graph.graph.input, *graph.graph.value_info, *graph.graph.output)
    }


def _reachable_sort(model):
    nodes = list(model.graph.node)
    producer = {v: n for n in nodes for v in n.output}
    ordered, seen, visiting = [], set(), set()

    def visit(name):
        node = producer.get(name)
        if node is None or id(node) in seen:
            return
        if id(node) in visiting:
            raise ValueError("Cyclic inference graph")
        visiting.add(id(node))
        for value in node.input:
            visit(value)
        visiting.remove(id(node))
        seen.add(id(node))
        ordered.append(node)

    for output in model.graph.output:
        visit(output.name)
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    used = {v for node in ordered for v in node.input}
    initializers = [v for v in model.graph.initializer if v.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    if not any(v.domain == "trt.plugins" for v in model.opset_import):
        model.opset_import.append(helper.make_opsetid("trt.plugins", 1))


def optimize_centernet(source, *, input_hw, with_prior):
    model = copy.deepcopy(source)
    shapes = _shapes(model)
    replacements = []
    for name, quality, boxes in (
        ("object", "object_quality_logits", "object_candidate_boxes"),
        *(() if with_prior else (("robot", "robot_quality_dense", "robot_boxes_dense"),)),
    ):
        producer = {v: n for n in model.graph.node for v in n.output}
        raw = []
        for field in ("heat", "offset", "size"):
            suffix = f"{name}_detector.detector.{field}.weight"
            candidates = [
                n
                for n in model.graph.node
                if n.op_type == "Conv" and len(n.input) > 1 and n.input[1].endswith(suffix)
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one raw {name} {field} convolution, found {len(candidates)}"
                )
            raw.append(candidates[0].output[0])
        shape = shapes.get(raw[0])
        if (
            not shape
            or len(shape) != 4
            or shape[1] != 1
            or min(shape) <= 0
            or shape[2:] != tuple((n + 3) // 4 for n in input_hw)
            or any(shapes.get(value) != (shape[0], 2, *shape[2:]) for value in raw[1:])
            or shapes.get(quality) != (shape[0], shape[2] * shape[3], 1)
            or shapes.get(boxes) != (shape[0], shape[2] * shape[3], 4)
        ):
            raise ValueError("Center decode dimensions disagree with the image grid")

        def unalias(value):
            while value in producer and producer[value].op_type == "Identity":
                value = producer[value].input[0]
            return value

        outputs = [unalias(quality), unalias(boxes)]
        if any(v not in producer for v in outputs):
            raise ValueError("Missing dense CenterNet export boundary")
        remove = {id(producer[v]) for v in outputs}
        nodes = [n for n in model.graph.node if id(n) not in remove]
        nodes.append(
            helper.make_node(
                "SceneFieldsCenterDecode",
                raw,
                outputs,
                name=f"{name}_center_decode_fused",
                domain="trt.plugins",
                image_h=int(input_hw[0]),
                image_w=int(input_hw[1]),
                size=0,
                plugin_version="1",
                plugin_namespace="",
            )
        )
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        replacements.append(dict(head=name, raw=raw, outputs=outputs))
    kept = [
        v for v in model.graph.output if v.name not in ("robot_quality_dense", "robot_boxes_dense")
    ]
    del model.graph.output[:]
    model.graph.output.extend(kept)
    _reachable_sort(model)
    return model, dict(plugin="SceneFieldsCenterDecode", branches=replacements)


def optimize_packed_rois(source):
    model = copy.deepcopy(source)
    shapes = _shapes(model)
    producer = {v: n for n in model.graph.node for v in n.output}
    remove = set()
    add = []
    branches = []
    for transpose in list(model.graph.node):
        if transpose.op_type != "Transpose" or _attributes(transpose).get("perm") != [
            0,
            2,
            1,
            3,
            4,
        ]:
            continue
        reshape = producer.get(transpose.input[0])
        grid = (
            producer.get(reshape.input[0])
            if reshape is not None and reshape.op_type == "Reshape"
            else None
        )
        if grid is None or grid.op_type != "GridSample":
            continue
        attributes = _attributes(grid)
        if (
            attributes.get("mode", b"linear") not in (b"linear", b"bilinear")
            or attributes.get("padding_mode", b"zeros") != b"zeros"
            or attributes.get("align_corners", 0) != 0
        ):
            continue
        output = transpose.output[0]
        shape = shapes.get(output)
        feature_shape = shapes.get(grid.input[0])
        if (
            not shape
            or len(shape) != 5
            or min(shape) <= 0
            or not feature_shape
            or len(feature_shape) != 4
        ):
            continue
        b, k, c, r, s = shape
        if r != s or feature_shape[:2] != (b, c):
            continue
        queue = deque([(grid.input[1], 0)])
        seen = set()
        candidates = []
        while queue:
            value, depth = queue.popleft()
            if value in seen:
                continue
            seen.add(value)
            if shapes.get(value) == (b, k, 4):
                candidates.append((depth, value))
                continue
            node = producer.get(value)
            if node is not None and depth < 40:
                queue.extend((v, depth + 1) for v in node.input)
        if not candidates:
            continue
        nearest = min(d for d, _ in candidates)
        boxes = {v for d, v in candidates if d == nearest}
        if len(boxes) != 1:
            raise ValueError(f"Ambiguous ROI box ancestry for {output}: {boxes}")
        boxes = boxes.pop()
        add.append(
            helper.make_node(
                "SceneFieldsPackedROISample",
                [grid.input[0], boxes],
                [output],
                name=f"packed_roi_{len(add)}",
                domain="trt.plugins",
                image_h=0,
                image_w=0,
                size=r,
                plugin_version="1",
                plugin_namespace="",
            )
        )
        remove.add(id(transpose))
        branches.append(dict(output=output, boxes=boxes, feature=grid.input[0], shape=shape))
    if not branches:
        raise ValueError("No supported packed bilinear ROI samples found")
    nodes = [n for n in model.graph.node if id(n) not in remove] + add
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    _reachable_sort(model)
    return model, dict(plugin="SceneFieldsPackedROISample", branches=branches)
