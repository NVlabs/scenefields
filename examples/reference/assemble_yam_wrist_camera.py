# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attach the pinned I2RT wrist assembly with fixed Gemini 305 appearance.

Generated robot assets remain external to the package. Uses the shared gripper
mesh to compose upstream optical coordinates into the supplied gripper frame.
"""

import argparse
import copy
import hashlib
import json
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

COMMIT = "efd1e43186abfc5a9659d8d50823dbc900198447"
CAMERA_SILVER = "0.65 0.65 0.65 1"
CAMERA_BLACK = "0.012 0.012 0.012 1"
MOUNT_PALETTE = {
    "black": [0.018, 0.018, 0.018],
    "dark_grey": [0.075, 0.075, 0.075],
    "dark_blue": [0.018, 0.035, 0.085],
}
SOURCES = {
    "LICENSE": ("LICENSE", "7cd0a0224a287ebd6c45703eb6623d264c7810f8958d65de8f99e87ccd9f4891"),
    "station.urdf": (
        "i2rt/robot_models/station/yam_station_linear_4310_d405/yam_station_linear_4310_d405.urdf",
        "5f7b5beee13c2df1986ac6e434c63e9fb9e381d33740d764556298a2a18919be",
    ),
    "assembly.stl": (
        "i2rt/robot_models/station/assets/d405_wrist_linear_4310.stl",
        "f01bcd92b447c3a44c1ad9345367628d4157fe4c07b545ccbf9bc4ae81115112",
    ),
    "gripper.stl": (
        "i2rt/robot_models/arm/yam/v1/assets/gripper.stl",
        "e0dad958755f0a9d58e6bea4f16fed2849146ae81c0dbd45487aff308cb49e58",
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_prepared_input(urdf):
    """Require a prepared model's manifest and verify its URDF/mesh inputs."""
    urdf = Path(urdf).resolve()
    manifest_path = urdf.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing prepared-model manifest: {manifest_path}. "
            "Prepare YAM from curobo_deploy's pinned asset recipe first."
        )
    files = json.loads(manifest_path.read_text())["files"]
    tree = ET.parse(urdf)
    required = [urdf]
    required.extend(
        (urdf.parent / node.attrib["filename"]).resolve()
        for node in [*tree.iter("mesh"), *tree.iter("texture")]
    )
    for path in required:
        if not path.is_relative_to(urdf.parent):
            raise ValueError(f"Prepared robot resource is outside its asset directory: {path}")
        relative = str(path.relative_to(urdf.parent))
        expected = files.get(relative)
        if isinstance(expected, dict):
            expected = expected.get("sha256")
        if not isinstance(expected, str) or sha(path) != expected:
            raise ValueError(f"Prepared robot checksum differs or is missing: {relative}")
    return manifest_path


def pose(node):
    value = np.eye(4)
    if node is not None:
        value[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        value[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
    return value


def origin(parent, transform):
    ET.SubElement(
        parent,
        "origin",
        {
            "xyz": " ".join(format(v, ".16g") for v in transform[:3, 3]),
            "rpy": " ".join(
                format(v, ".16g") for v in Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")
            ),
        },
    )


def camera_visual_parts(body):
    """Partition the existing surface into silver housing and black front.

    The optical frame looks along +Z. A 1.5 mm silver bezel surrounds the
    rounded black panel. Collision triangles and the overall envelope are
    unchanged. This is an appearance approximation of the pinned mesh, not
    a claim that the upstream assembly is official Gemini CAD.
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import triangulate

    lo, hi = body.bounds
    if not np.allclose(hi - lo, [0.042, 0.042, 0.023], atol=1e-5):
        raise ValueError("Expected the pinned 42 x 42 x 23 mm camera body")
    panel = box(lo[0] + 0.0015, lo[1] + 0.0015, hi[0] - 0.0015, hi[1] - 0.0015)
    panel = panel.buffer(-0.003).buffer(0.003, quad_segs=8)
    triangles = {"housing": [], "front": []}
    for triangle, normal in zip(body.triangles, body.face_normals, strict=True):
        if normal[2] > 0.99 and np.min(triangle[:, 2]) > hi[2] - 1e-6:
            polygon = Polygon(triangle[:, :2])
            for name, region in [
                ("front", polygon.intersection(panel)),
                ("housing", polygon.difference(panel)),
            ]:
                for part in triangulate(region):
                    if part.area > 1e-16 and region.covers(part):
                        xy = np.asarray(part.exterior.coords)[:3]
                        xyz = np.c_[xy, np.full(3, triangle[:, 2].mean())]
                        if np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])[2] < 0:
                            xyz = xyz[::-1]
                        triangles[name].append(xyz)
        else:
            # Keep recessed optics dark too, without recoloring side/back ports.
            center = triangle.mean(axis=0)
            optics = min(np.linalg.norm(center[:2] - [x, 0]) for x in [0, 0.018]) < 0.0057
            name = "front" if optics and center[2] > hi[2] - 0.003 else "housing"
            triangles[name].append(triangle)
    result = {}
    for name, faces in triangles.items():
        vertices = np.asarray(faces).reshape(-1, 3)
        result[name] = trimesh.Trimesh(
            vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False
        )
    if not np.isclose(sum(m.area for m in result.values()), body.area, rtol=1e-6):
        raise ValueError("Camera visual partition lost surface area")
    return result


def add_camera_visuals(link, body, assets):
    """Write fixed camera materials as separate visuals on the same link."""
    for name, mesh in camera_visual_parts(body).items():
        relative = f"assets/camera_{name}.stl"
        mesh.export(assets.parent / relative)
        visual = ET.SubElement(link, "visual", name="gemini305_" + name)
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "mesh", filename=relative)
        material = ET.SubElement(visual, "material", name="gemini305_" + name)
        ET.SubElement(material, "color", rgba=CAMERA_SILVER if name == "housing" else CAMERA_BLACK)


def fit_parts(parts, directory):
    import torch
    from curobo.sphere_fit import SphereFitType, fit_spheres_to_mesh

    torch.set_num_threads(4)
    results = []
    for index, part in enumerate(parts):
        offset = part.bounds.mean(axis=0)
        scale = 1 / np.linalg.norm(part.extents)
        mesh = part.copy()
        mesh.apply_translation(-offset)
        mesh.apply_scale(scale)
        np.random.seed(20261204 + index)
        torch.manual_seed(20261204 + index)
        fit = fit_spheres_to_mesh(
            mesh,
            num_spheres=[32, 24, 16, 12][index],
            fit_type=SphereFitType.MORPHIT,
            iterations=800,
            coverage_weight=10000.0,
            protrusion_weight=100.0,
            compute_metrics=False,
        )
        if fit.debug_info["fallback_used"] or fit.debug_info["used_convex_hull"]:
            raise ValueError(f"Camera sphere fit failed: {fit.debug_info}")
        centers = fit.centers.cpu().numpy() / scale + offset
        radii = fit.radii.cpu().numpy() / scale + 0.001
        points, _ = trimesh.sample.sample_surface(part, 20000, seed=421 + index)
        gap = np.maximum(
            np.min(np.linalg.norm(points[:, None] - centers, axis=2) - radii, axis=1), 0
        )
        metrics = {
            "coverage_2mm": float(np.mean(gap <= 0.002)),
            "gap_max_mm": float(gap.max() * 1000),
            "gap_p95_mm": float(np.quantile(gap, 0.95) * 1000),
        }
        if metrics["coverage_2mm"] < 0.98 or metrics["gap_max_mm"] > 5:
            raise ValueError(f"Camera sphere coverage failed: {metrics}")
        results.append(
            {
                "spheres": [
                    {"center": c.tolist(), "radius": float(r)} for c, r in zip(centers, radii)
                ],
                "surface_metrics": metrics,
                "fit_debug": fit.debug_info,
            }
        )
        print(
            json.dumps(
                {"phase": "camera_sphere_fit", "part": index, "count": len(centers), **metrics}
            ),
            flush=True,
        )
    (directory / "camera_sphere_fits.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.urdf.resolve()
    verify_prepared_input(source)
    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    stage = target.with_name(target.name + ".staging")
    stage.mkdir(parents=True)
    upstream = stage / "upstream"
    upstream.mkdir()
    for name, (path, digest) in SOURCES.items():
        url = f"https://raw.githubusercontent.com/i2rt-robotics/i2rt/{COMMIT}/{path}"
        (upstream / name).write_bytes(urllib.request.urlopen(url, timeout=60).read())
        if sha(upstream / name) != digest:
            raise ValueError(f"Upstream checksum mismatch: {name}")
    tree = ET.parse(source)
    root = tree.getroot()
    if root.find("link[@name='wrist_camera']") is not None:
        raise ValueError("Wrist camera is already installed")
    gripper = root.find("link[@name='gripper']")
    visual = gripper.find("visual[@name='linear_4310_gripper']")
    if visual is None:
        raise ValueError("Expected a linear-4310 gripper visual")
    local_mesh_path = source.parent / visual.find("geometry/mesh").get("filename")
    local_mesh = trimesh.load(local_mesh_path, force="mesh")
    upstream_mesh = trimesh.load(upstream / "gripper.stl", force="mesh")
    # Mesh coordinates must agree before their visual origins can align frames.
    from scipy.spatial import cKDTree

    error = max(
        cKDTree(a.vertices).query(b.vertices)[0].max()
        for a, b in [(local_mesh, upstream_mesh), (upstream_mesh, local_mesh)]
    )
    if error > 1e-6:
        raise ValueError(f"Gripper mesh coordinates differ by {error} m")
    station = ET.parse(upstream / "station.urdf")
    upstream_gripper = station.find("link[@name='left_gripper']/visual")
    transform = (
        pose(visual.find("origin"))
        @ np.linalg.inv(pose(upstream_gripper.find("origin")))
        @ pose(station.find("joint[@name='left_camera_joint']/origin"))
    )
    assets = stage / "assets"
    assets.mkdir()
    sources = {str(source): sha(source), str(args.robot_config.resolve()): sha(args.robot_config)}
    provenance_files = {
        source.parent / name
        for name in ("manifest.json", "derivation.json", "upstream_preparation_manifest.json")
    }
    provenance_files.update(source.parent.rglob("LICENSE*"))
    provenance_files.update(source.parent.rglob("*.license"))
    for path in sorted(provenance_files):
        if path.is_file():
            destination = stage / "base_provenance" / path.relative_to(source.parent)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            sources[str(path)] = sha(path)
    for node in root.iter("mesh"):
        path = (source.parent / node.get("filename")).resolve()
        digest = sha(path)
        sources[str(path)] = digest
        relative = Path("assets") / (digest[:16] + path.suffix)
        shutil.copy2(path, stage / relative)
        node.set("filename", str(relative))
    parts = sorted(
        trimesh.load(upstream / "assembly.stl", force="mesh").split(only_watertight=False),
        key=lambda m: -m.area,
    )
    if len(parts) != 4 or not np.allclose(parts[1].extents, [0.042, 0.042, 0.023], atol=1e-5):
        raise ValueError("Pinned D405 assembly component layout changed")
    groups = {"wrist_camera": [1], "wrist_camera_mount": [0, 2, 3]}
    fits = fit_parts(parts, stage)
    for link_name, indices in groups.items():
        link = ET.SubElement(root, "link", name=link_name)
        for i in indices:
            relative = f"assets/camera_part_{i}.stl"
            parts[i].export(stage / relative)
            for kind in ("visual", "collision"):
                if kind == "visual" and link_name == "wrist_camera":
                    add_camera_visuals(link, parts[i], assets)
                    continue
                element = ET.SubElement(link, kind, name=f"{link_name}_{i}_{kind}")
                origin(element, np.eye(4))
                geometry = ET.SubElement(element, "geometry")
                ET.SubElement(geometry, "mesh", filename=relative)
                if kind == "visual":
                    material = ET.SubElement(element, "material", name=link_name + "_default")
                    ET.SubElement(material, "color", rgba="0.18 0.18 0.18 1")
        joint = ET.SubElement(root, "joint", name=link_name + "_joint", type="fixed")
        origin(joint, transform)
        ET.SubElement(joint, "parent", link="gripper")
        ET.SubElement(joint, "child", link=link_name)
    ET.indent(tree)
    tree.write(stage / "yam_wrist_camera.urdf", encoding="unicode", xml_declaration=True)
    config = yaml.safe_load(args.robot_config.read_text())
    kin = config.get("robot_cfg", config).get("kinematics", config)
    kin["urdf_path"] = str(target / "yam_wrist_camera.urdf")
    kin["asset_root_path"] = str(target)
    baseline_spheres = copy.deepcopy(kin["collision_spheres"])
    for name, indices in groups.items():
        kin["collision_spheres"][name] = [s for i in indices for s in fits[i]["spheres"]]
        kin["collision_link_names"].append(name)
        kin["mesh_link_names"].append(name)
        kin["self_collision_buffer"][name] = 0.0
        kin["self_collision_ignore"][name] = ["gripper", "link5", *[n for n in groups if n != name]]
    for name, spheres in baseline_spheres.items():
        assert spheres == kin["collision_spheres"][name]
    (stage / "robot.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    (stage / "provenance.json").write_text(
        json.dumps(
            {
                "repository": "https://github.com/i2rt-robotics/i2rt",
                "commit": COMMIT,
                "sources": sources,
                "upstream_files": SOURCES,
                "shared_gripper_max_vertex_error_m": float(error),
                "T_local_gripper_from_camera_optical": transform.tolist(),
                "camera_body_component": 1,
                "mount_and_accessory_components": [0, 2, 3],
                "component_rule": "Area-sorted connected solids; camera envelope is 42 x 42 x 23 mm",
                "camera_appearance": {
                    "reference": "https://store.orbbec.com/products/gemini-305",
                    "housing": "fixed silver",
                    "front": "fixed black; +Z optical side",
                    "randomized_links": ["wrist_camera_mount"],
                    "geometry": "Pinned I2RT assembly with visual material partition; not official Gemini CAD",
                },
                "camera_frame_convention": "x right, y down, z forward",
                "inertial_policy": "No camera dynamics modeled; static SDG asset",
                "sphere_radius_padding_m": 0.001,
                "baseline_spheres_preserved": True,
            },
            indent=2,
        )
        + "\n"
    )
    (stage / "sha256_manifest.json").write_text(
        json.dumps(
            {str(p.relative_to(stage)): sha(p) for p in sorted(stage.rglob("*")) if p.is_file()},
            indent=2,
        )
        + "\n"
    )
    stage.rename(target)
    print(
        json.dumps(
            {
                "phase": "assembled",
                "output": str(target),
                "total_spheres": sum(map(len, kin["collision_spheres"].values())),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
