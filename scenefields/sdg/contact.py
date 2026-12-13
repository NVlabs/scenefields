# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configured parallel-jaw closure and bilateral geometric contact checks."""

from __future__ import annotations

import numpy as np


class ContactRejected(RuntimeError):
    pass


class GripperContact:
    def __init__(self, urdf, settings):
        import trimesh
        import yourdfpy

        self.robot = yourdfpy.URDF.load(
            str(urdf), build_collision_scene_graph=True, load_collision_meshes=True
        )
        self.settings = settings
        if len(settings["pad_links"]) != 2:
            raise ValueError("Configure two gripper pad links")
        self.solids = trimesh.collision.CollisionManager()
        self.pads = [trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()]
        self.parts = []
        scene = self.robot.collision_scene
        matches = [0, 0]
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph.get(frame_to=node)
            mesh = scene.geometry[key]
            self.solids.add_object(node, mesh, transform=transform)
            ancestors = {node}
            parent = scene.graph.transforms.parents.get(node)
            while parent is not None and parent not in ancestors:
                ancestors.add(parent)
                parent = scene.graph.transforms.parents.get(parent)
            pad_indices = []
            for index, link in enumerate(settings["pad_links"]):
                if link in ancestors:
                    self.pads[index].add_object(node, mesh, transform=transform)
                    matches[index] += 1
                    pad_indices.append(index)
            self.parts.append((node, mesh, pad_indices))
        if not all(matches):
            raise ValueError("Configured gripper pad links have no collision geometry")

    def close(self, joints, target_mesh, T_robot_from_object):
        import trimesh

        settings = self.settings
        joint = settings["joint"]
        clearance = float(settings.get("clearance_m", 0.0001))
        tolerance = float(settings.get("tolerance_m", 0.0005))
        other = trimesh.collision.CollisionManager()
        other.add_object("object", target_mesh, transform=T_robot_from_object)
        object_solid = target_mesh.copy()
        object_solid.apply_transform(T_robot_from_object)
        components = object_solid.split(only_watertight=False)
        if not components or not all(c.is_watertight and c.volume > 0 for c in components):
            raise ContactRejected("Object contact geometry must contain closed solids")
        values = np.linspace(
            float(settings["open"]), float(settings["closed"]), int(settings.get("steps", 128))
        )
        for value in values:
            state = {**joints, joint: float(value)}
            self.robot.update_cfg(state)
            scene = self.robot.collision_scene
            solids, pads = self.solids, self.pads
            for node, _, pad_indices in self.parts:
                transform, _ = scene.graph.get(frame_to=node)
                solids.set_transform(node, transform)
                for index in pad_indices:
                    pads[index].set_transform(node, transform)
            if solids.in_collision_other(other):
                break
            gaps = [float(pad.min_distance_other(other)) for pad in pads]
            if max(gaps) <= tolerance and min(gaps) >= clearance:
                directions = []
                for pad in pads:
                    distance, names, data = pad.min_distance_other(
                        other, return_names=True, return_data=True
                    )
                    pad_name = next(name for name in names if name != "object")
                    direction = (data.point("object") - data.point(pad_name)) / max(distance, 1e-12)
                    directions.append(direction)
                if np.dot(directions[0], directions[1]) > -0.25:
                    raise ContactRejected("Pad contacts are not opposing")
                if pads[0].in_collision_other(pads[1]):
                    raise ContactRejected("Gripper pads intersect")
                for node, mesh, _ in self.parts:
                    transform, _ = scene.graph.get(frame_to=node)
                    solid = mesh.copy()
                    solid.apply_transform(transform)
                    probes = np.array([c.vertices[0] for c in solid.split(only_watertight=False)])
                    if len(probes) and any(c.contains(probes).any() for c in components):
                        raise ContactRejected("Robot geometry is contained in target")
                    if (
                        solid.is_watertight
                        and solid.contains(np.array([c.vertices[0] for c in components])).any()
                    ):
                        raise ContactRejected("Target is contained in robot geometry")
                return state, {
                    "pad_distances_m": gaps,
                    "gripper_joint": float(value),
                    "contact_rule": "bilateral_clearance_no_penetration",
                }
        raise ContactRejected("No bilateral nonpenetrating gripper contact")
