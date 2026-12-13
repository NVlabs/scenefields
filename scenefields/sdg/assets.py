# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object preparation with local file provenance and optional procedural assets."""

from __future__ import annotations

import glob
import json
import shlex
from functools import lru_cache
from pathlib import Path

import numpy as np

from scenefields.scene import file_state, resolve_path


def asset_files(path):
    """Record metadata for a mesh and its external OBJ/MTL/glTF resources."""
    pending = [Path(path).resolve()]
    files = {}
    while pending:
        current = pending.pop()
        if str(current) in files:
            continue
        files[str(current)] = file_state(current)
        references = []
        suffix = current.suffix.lower()
        if suffix in {".obj", ".mtl"}:
            for line in current.read_text(errors="replace").splitlines():
                # Vertex/normal/face lines cannot name external resources.
                # Running shlex over millions of those lines dominated OBJ
                # dependency discovery even with every file in the OS cache.
                token = line.split(None, 1)
                if not token:
                    continue
                command = token[0].lower()
                if (
                    command != "mtllib"
                    and not command.startswith("map_")
                    and command not in {"bump", "disp", "decal", "norm"}
                ):
                    continue
                fields = shlex.split(line, comments=True)
                if fields and fields[0] == "mtllib":
                    references.extend(fields[1:])
                elif fields and (
                    fields[0].lower().startswith("map_")
                    or fields[0].lower() in {"bump", "disp", "decal", "norm"}
                ):
                    references.append(fields[-1])
        elif suffix == ".gltf":
            gltf = json.loads(current.read_text())
            references = [
                item["uri"]
                for field in ("buffers", "images")
                for item in gltf.get(field, [])
                if "uri" in item and not item["uri"].startswith("data:")
            ]
        pending.extend((current.parent / name).resolve() for name in references)
    return files


def prepare_assets(config, cache):
    import trimesh

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for source in config["objects"]["sources"]:
        if source.get("category_id", 0) != 0:
            raise ValueError("Only category_id 0 (object) is supported, including container meshes")
        paths = []
        if "meshes" in source:
            for pattern in source["meshes"]:
                paths.extend(Path(x) for x in sorted(glob.glob(str(resolve_path(config, pattern)))))
        if "procedural" in source:
            from ._procedural import materialize, sample_asset_spec

            rng = np.random.default_rng(int(config.get("seed", 42)))
            families = source["procedural"]
            for index in range(int(source.get("pool_size", 50))):
                item = materialize(cache, sample_asset_spec(families[index % len(families)], rng))
                paths.append(cache / item["mesh"])
        if not paths:
            raise ValueError(f"No objects matched source {source}")
        units = {"m": 1.0, "cm": 0.01, "mm": 0.001}
        if source.get("units", "m") not in units:
            raise ValueError("Object units must be m, cm, or mm")
        for path in paths:
            scene = trimesh.load(path, force="scene", process=False)
            mesh = (
                scene.to_mesh()
                if hasattr(scene, "to_mesh")
                else trimesh.util.concatenate(scene.dump())
            )
            if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ValueError(f"Invalid mesh: {path}")
            records.append(
                {
                    "asset_id": f"asset_{len(records):06d}",
                    "source_path": str(path.resolve()),
                    "unit_scale": units[source.get("units", "m")],
                    "bounds": mesh.bounds.tolist(),
                    "size_range": source.get("longest_axis_m"),
                    "category_id": int(source.get("category_id", 0)),
                    "source_files": asset_files(path),
                }
            )
    # Retain each distinct source configuration; it may intentionally use different scales.
    (cache / "assets.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


@lru_cache(maxsize=128)
def _asset_geometry(path, identity):
    """Load prepared geometry once per worker and file-metadata identity."""
    import trimesh

    scene = trimesh.load(path, force="scene", process=False)
    return scene.to_mesh() if hasattr(scene, "to_mesh") else trimesh.util.concatenate(scene.dump())


def asset_mesh(record, scale=1.0):
    identity = (
        json.dumps(record["source_files"], sort_keys=True)
        if record.get("source_files") else record["asset_id"]
    )
    mesh = _asset_geometry(record["source_path"], identity).copy()
    mesh.apply_scale(record["unit_scale"] * scale)
    return mesh


def appearance_files(config):
    appearance = config.get("appearance", {})
    paths = [
        value
        for field in ("hdris", "object_textures", "table_textures")
        for value in appearance.get(field, [])
    ]
    if appearance.get("table_texture"):
        paths.append(appearance["table_texture"])
    return {
        str(resolve_path(config, path)): file_state(resolve_path(config, path)) for path in paths
    }
