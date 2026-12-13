# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configured table support with exact FCL collision checks."""

from __future__ import annotations

import numpy as np

from scenefields.scene import pose_matrix

from .assets import asset_mesh
from .collision import CollisionMesh


class PlacementRejected(RuntimeError):
    pass


def place_objects(config, assets, rng):
    import trimesh

    environment = config["environment"]
    table = environment["table"]
    table_pose = pose_matrix(table.get("pose", {}))
    extents = np.asarray(table["size_m"], float)
    region = table.get(
        "placement_region_xy_m",
        [[-extents[0] / 2, extents[0] / 2], [-extents[1] / 2, extents[1] / 2]],
    )
    manager = trimesh.collision.CollisionManager()
    solids = []
    for fixed in environment.get("fixed", []):
        if "primitive" in fixed:
            mesh = trimesh.creation.box(fixed["primitive"]["box_m"])
        else:
            from scenefields.scene import resolve_path

            mesh = trimesh.load(resolve_path(config, fixed["mesh"]), force="mesh")
        transform = pose_matrix(fixed.get("pose", {}))
        manager.add_object(fixed["id"], mesh, transform=transform)
        solids.append((CollisionMesh(mesh), transform))
    bounds = config["objects"].get("count_range", [3, 10])
    count = int(rng.integers(bounds[0], bounds[1] + 1))
    result = []
    for index in range(count):
        record = assets[int(rng.integers(len(assets)))]
        scale = 1.0
        if record["size_range"]:
            scale = float(rng.uniform(*record["size_range"])) / (
                np.max(np.diff(np.asarray(record["bounds"]), axis=0)) * record["unit_scale"]
            )
        mesh = asset_mesh(record, scale)
        candidate = trimesh.collision.CollisionManager()
        candidate.add_object("candidate", mesh)
        solid = CollisionMesh(mesh)
        for _ in range(200):
            theta = float(rng.uniform(-np.pi, np.pi))
            local = pose_matrix({"quaternion_wxyz": [np.cos(theta / 2), 0, 0, np.sin(theta / 2)]})
            rotated = mesh.copy()
            rotated.apply_transform(local)
            low, high = rotated.bounds
            xmin, xmax = region[0][0] - low[0], region[0][1] - high[0]
            ymin, ymax = region[1][0] - low[1], region[1][1] - high[1]
            if xmin >= xmax or ymin >= ymax:
                break
            local[:3, 3] = [
                rng.uniform(xmin, xmax),
                rng.uniform(ymin, ymax),
                extents[2] / 2 + table.get("placement_surface_offset_m", 0.0) - low[2] + 0.0001,
            ]
            world = table_pose @ local
            candidate.set_transform("candidate", world)
            if not manager.in_collision_other(candidate) and not any(
                solid.contains_overlap(other, world, transform) for other, transform in solids
            ):
                manager.add_object(f"object_{index}", mesh, transform=world)
                solids.append((solid, world))
                result.append(
                    {
                        **record,
                        "scene_instance_id": index + 1,
                        "scale": scale,
                        "T_world_from_object": world.tolist(),
                    }
                )
                break
        else:
            raise PlacementRejected("object placement attempts exhausted")
        if len(result) != index + 1:
            raise PlacementRejected("object does not fit support region")
    return result
