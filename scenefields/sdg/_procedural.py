# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Procedural asset helpers extracted from the existing SDG generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import scene_synthesizer as synth
import trimesh
from scene_synthesizer import procedural_assets as pa

ASSET_VERSION = 3


def sample_between(rng: np.random.Generator, lower: float, upper: float) -> float:
    return round(float(rng.uniform(lower, upper)), 6)


def sample_asset_spec(family: str, rng: np.random.Generator) -> dict[str, Any]:
    if family == "box":
        parameters = {
            "extents": [
                sample_between(rng, 0.045, 0.160),
                sample_between(rng, 0.045, 0.160),
                sample_between(rng, 0.030, 0.220),
            ]
        }
    elif family == "mug":
        width = sample_between(rng, 0.055, 0.100)
        height = sample_between(rng, 0.065, 0.145)
        parameters = {
            "width": width,
            "height": height,
            "thickness": sample_between(rng, 0.0025, 0.0050),
            "bottom_flatness_radius": round(width * sample_between(rng, 0.22, 0.34), 6),
            "handle_width": round(width * sample_between(rng, 0.12, 0.20), 6),
            "handle_depth": round(width * sample_between(rng, 0.32, 0.52), 6),
            "handle_height": round(height * sample_between(rng, 0.50, 0.76), 6),
        }
    elif family == "bowl":
        width = sample_between(rng, 0.080, 0.180)
        parameters = {
            "width": width,
            "height": sample_between(rng, 0.030, 0.080),
            "thickness": sample_between(rng, 0.0025, 0.0050),
            "bottom_flatness_radius": round(width * sample_between(rng, 0.18, 0.32), 6),
        }
    elif family == "glass":
        width = sample_between(rng, 0.050, 0.100)
        parameters = {
            "width": width,
            "height": sample_between(rng, 0.075, 0.170),
            "thickness": sample_between(rng, 0.0020, 0.0040),
            "bottom_flatness_radius": round(width * sample_between(rng, 0.22, 0.34), 6),
        }
    elif family == "plate":
        width = sample_between(rng, 0.100, 0.220)
        parameters = {
            "width": width,
            "height": sample_between(rng, 0.012, 0.035),
            "thickness": sample_between(rng, 0.0020, 0.0040),
            "bottom_flatness_radius": round(width * sample_between(rng, 0.15, 0.28), 6),
        }
    elif family == "lever_switch":
        lever_length = sample_between(rng, 0.055, 0.140)
        lever_width = sample_between(rng, 0.16, 0.26) * lever_length
        lever_depth = sample_between(rng, 0.09, 0.18) * lever_length
        parameters = {
            "lever_length": lever_length,
            "lever_width": round(lever_width, 6),
            "lever_depth": round(lever_depth, 6),
            "lever": str(rng.choice(("box", "cylinder"))),
            "tip": str(rng.choice(("sphere", "cylinder"))),
            "tip_size": round(lever_width * sample_between(rng, 1.0, 1.55), 6),
            "tip_width": round(lever_depth * sample_between(rng, 0.8, 1.5), 6),
            "base": True,
            "base_extents": [
                round(lever_length * sample_between(rng, 0.42, 0.68), 6),
                round(lever_width * sample_between(rng, 1.7, 2.8), 6),
                round(lever_width * sample_between(rng, 0.65, 1.15), 6),
            ],
        }
    elif family == "knob":
        width = sample_between(rng, 0.035, 0.095)
        knot_0 = sample_between(rng, 0.18, 0.44)
        parameters = {
            "width": width,
            "height": width,
            "depth": sample_between(rng, 0.028, 0.085),
            "base_ratio": sample_between(rng, 0.24, 0.62),
            "knob_ratio": sample_between(rng, 0.38, 0.78),
            "knot_0": knot_0,
            "knot_1": round(1.0 - knot_0, 6),
            "num_sections": int(rng.integers(16, 49)),
            "num_depth_sections": int(rng.integers(16, 29)),
        }
    elif family == "handle":
        parameters = {
            "width": sample_between(rng, 0.080, 0.220),
            "height": sample_between(rng, 0.030, 0.095),
            "depth": sample_between(rng, 0.009, 0.030),
            "straight_ratio": sample_between(rng, 0.35, 1.70),
            "curvature_ratio": sample_between(rng, 0.15, 0.95),
            "num_segments_curvature": int(rng.integers(10, 21)),
            "num_segments_cross_section": int(rng.integers(4, 13)),
            "aspect_ratio_cross_section": sample_between(rng, 0.45, 1.25),
        }
    elif family == "handwheel":
        radius = sample_between(rng, 0.040, 0.095)
        rim_width = sample_between(rng, 0.006, min(0.016, radius * 0.22))
        parameters = {
            "radius": radius,
            "rim_width": rim_width,
            "num_spokes": int(rng.integers(3, 7)),
            "spoke_angle": sample_between(rng, 0.0, 0.28),
            "spoke_width": sample_between(rng, 0.005, min(0.014, radius * 0.20)),
            "hub_height": sample_between(rng, 0.014, 0.038),
            "hub_radius": sample_between(rng, 0.008, min(0.022, radius * 0.30)),
            "handle_height": (0.0 if rng.random() < 0.60 else sample_between(rng, 0.020, 0.060)),
            "num_major_segments": 32,
            "num_minor_segments": 16,
        }

    else:
        raise ValueError(f"Unknown procedural asset family: {family}")
    return {"family": family, "parameters": parameters}


def make_asset(spec: dict[str, Any]) -> Any:
    family = str(spec["family"])
    parameters = dict(spec["parameters"])
    if family == "box":
        return synth.BoxAsset(**parameters)
    common = {"origin": ("com", "com", "bottom")}
    if family == "mug":
        return pa.MugAsset(**parameters, **common)
    if family == "bowl":
        return pa.BowlAsset(**parameters, **common)
    if family == "glass":
        return pa.GlassAsset(**parameters, **common)
    if family == "plate":
        return pa.PlateAsset(**parameters, **common)
    if family == "lever_switch":
        return pa.LeverSwitchAsset(**parameters, **common)
    if family == "knob":
        return pa.KnobAsset(**parameters, **common)
    if family == "handle":
        return pa.HandleAsset(**parameters, **common)
    if family == "handwheel":
        return pa.HandWheelAsset(**parameters, **common)
    raise ValueError(f"Unknown procedural asset family: {family}")


def as_mesh(value: Any) -> trimesh.Trimesh:
    if isinstance(value, trimesh.Scene):
        pieces = [piece for piece in value.dump() if isinstance(piece, trimesh.Trimesh)]
        if not pieces:
            raise ValueError("Scene Synthesizer asset contains no triangle geometry")
        value = trimesh.util.concatenate(pieces)
    if not isinstance(value, trimesh.Trimesh) or not len(value.vertices):
        raise ValueError("Scene Synthesizer asset contains no triangle mesh")
    mesh = value.copy()
    if not np.isfinite(mesh.vertices).all() or np.any(mesh.extents <= 1.0e-6):
        raise ValueError("Scene Synthesizer asset has invalid geometry")
    mesh.remove_unreferenced_vertices()
    return mesh


def asset_manifest(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "asset_version": ASSET_VERSION,
        "generator": Path(__file__).name,
        "scene_synthesizer_version": str(synth.__version__),
        "family": spec["family"],
        "parameters": spec["parameters"],
    }


def materialize(output_dir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    manifest = asset_manifest(spec)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Reuse an exact recipe, including the generator version. Numeric IDs identify
    # local cache entries; recipe contents determine whether an entry is reusable.
    stem = None
    for candidate in sorted(output_dir.glob(f"{spec['family']}_*.json")):
        if candidate.name.endswith(".partial.json"):
            continue
        if candidate.with_suffix(".obj").is_file() and json.loads(candidate.read_text()) == manifest:
            stem = candidate.stem
            break
    if stem is None:
        index = 0
        while any(output_dir.glob(f"{spec['family']}_{index:06d}.*")):
            index += 1
        stem = f"{spec['family']}_{index:06d}"
    asset_id = stem.removeprefix(f"{spec['family']}_")
    mesh_path = output_dir / f"{stem}.obj"
    manifest_path = output_dir / f"{stem}.json"

    mesh = as_mesh(make_asset(spec).mesh())
    if not mesh_path.is_file():
        partial_mesh = output_dir / f"{stem}.partial.obj"
        partial_mesh.unlink(missing_ok=True)
        mesh.export(partial_mesh)
        partial_mesh.replace(mesh_path)
    if not manifest_path.is_file():
        partial_manifest = output_dir / f"{stem}.partial.json"
        partial_manifest.unlink(missing_ok=True)
        partial_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        partial_manifest.replace(manifest_path)

    return {
        "asset_id": asset_id,
        "family": spec["family"],
        "mesh": mesh_path.name,
        "manifest": manifest_path.name,
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.faces),
        "extents_m": [float(value) for value in mesh.extents],
    }
