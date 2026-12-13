# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Solid containment checks supplementing FCL triangle intersections."""

import numpy as np


class CollisionMesh:
    """Cache closed surfaces and one surface probe per connected component."""

    def __init__(self, mesh):
        import trimesh

        self.convex = mesh.is_convex
        self.corners = trimesh.bounds.corners(mesh.bounds)
        if self.convex:
            components = [mesh]
        else:
            # Preserve existing closed components, including touching CAD parts.
            components = mesh.split(only_watertight=False, repair=False)
            closed = [part for part in components if part.is_watertight]
            open_parts = [part for part in components if not part.is_watertight]
            # Imported visual meshes can duplicate vertices at UV/normal seams.
            # Weld positions for topology checks without filling actual openings.
            if open_parts:
                surface = trimesh.util.concatenate(open_parts)
                surface.merge_vertices(merge_tex=True, merge_norm=True)
                # Repair would close intentional openings and change geometry.
                components = closed + surface.split(only_watertight=False, repair=False)
        self.probes = np.array([part.vertices[0] for part in components])
        self.solids = [
            (part, 1 if part.volume >= 0 else -1) for part in components if part.is_watertight
        ]

    @staticmethod
    def _transform(points, transform):
        return points @ transform[:3, :3].T + transform[:3, 3]

    def _contains(self, points):
        # Nonzero winding preserves inward-facing cavities while overlapping
        # outward-facing components remain solid rather than cancelling by parity.
        winding = np.zeros(len(points), dtype=np.int32)
        for solid, direction in self.solids:
            winding += solid.contains(points) * direction
        return winding != 0

    def contains_overlap(self, other, transform, other_transform):
        """Check both directions after FCL found no surface intersection.

        With no intersecting surfaces, each connected surface lies wholly inside
        or outside a closed volume, so one vertex per component is sufficient.
        """
        if self.convex and other.convex:
            return False  # FCL already uses solid convex collision geometry.
        bounds = self._transform(self.corners, transform)
        other_bounds = self._transform(other.corners, other_transform)
        if (bounds.max(0) < other_bounds.min(0)).any() or (
            other_bounds.max(0) < bounds.min(0)
        ).any():
            return False
        if self.solids:
            relative = np.linalg.inv(transform) @ other_transform
            if self._contains(self._transform(other.probes, relative)).any():
                return True
        if other.solids:
            relative = np.linalg.inv(other_transform) @ transform
            if other._contains(self._transform(self.probes, relative)).any():
                return True
        return False
