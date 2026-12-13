# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""URDF asset resolution and simulator-independent named joint metadata."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from scenefields.scene import file_state, resolve_path

from .assets import asset_files


def prepare_urdf(config, cache):
    robot = config["robot"]
    source = resolve_path(config, robot["urdf"])
    tree = ET.parse(source)
    roots = {
        name: resolve_path(config, value) for name, value in robot.get("package_roots", {}).items()
    }
    files = {str(source): file_state(source)}
    for node in [*tree.getroot().iter("mesh"), *tree.getroot().iter("texture")]:
        reference = node.attrib["filename"]
        if reference.startswith("package://"):
            package, relative = reference[10:].split("/", 1)
            if package not in roots:
                raise ValueError(f"Unknown URDF package {package}")
            path = roots[package] / relative
        elif reference.startswith("file://"):
            path = Path(reference[7:])
        else:
            path = Path(reference)
            if not path.is_absolute():
                path = source.parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        files.update(asset_files(path))
        node.set("filename", str(path))
    joints = {}
    for joint in tree.getroot().iter("joint"):
        kind = joint.attrib["type"]
        if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
            raise ValueError(f"Unsupported URDF joint {joint.attrib['name']}: {kind}")
        mimic = joint.find("mimic")
        joints[joint.attrib["name"]] = {
            "kind": kind,
            "mimic": dict(mimic.attrib) if mimic is not None else None,
        }
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / "resolved.urdf"
    tree.write(output, encoding="unicode")
    return output, joints, files


def complete_joints(values, joint_metadata):
    result = dict(values)
    unresolved = {name: data["mimic"] for name, data in joint_metadata.items() if data["mimic"]}
    while unresolved:
        changed = False
        for name, mimic in list(unresolved.items()):
            if mimic["joint"] in result:
                result[name] = result[mimic["joint"]] * float(mimic.get("multiplier", 1)) + float(
                    mimic.get("offset", 0)
                )
                del unresolved[name]
                changed = True
        if not changed:
            raise ValueError("Mimic joints contain a cycle or unresolved source")
    return result
