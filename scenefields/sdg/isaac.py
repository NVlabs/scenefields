# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac renderer for configured robots, fixed geometry, objects, and named rigs."""

from __future__ import annotations

import asyncio
import json
import time
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import numpy as np

from scenefields.data import instance_annotations
from scenefields.scene import camera_intrinsics, pose_matrix, resolve_path

from .assets import asset_files

ANNOTATION_FAILURE_EXIT_CODE = 76


class UnlabelledGeometryError(RuntimeError):
    """A captured depth pixel has no corresponding semantic label."""

    def __init__(self, message, *, diagnostic=None, arrays=None):
        super().__init__(message)
        self.diagnostic = diagnostic
        self.arrays = arrays


def annotation_array(raw, hw, name, *, color=False):
    """Reject incomplete annotator buffers until a synchronized capture is ready."""
    value = np.asarray(raw.get("data") if isinstance(raw, dict) else raw)
    h, w = hw
    if color:
        if value.shape in ((h, w, 3), (h, w, 4)):
            return value[..., :3].astype(np.uint8)
    else:
        if value.shape == (h, w, 1):
            value = value[..., 0]
        if value.shape == (h, w):
            return value
    raise UnlabelledGeometryError(
        f"Incomplete {name} annotations: expected {h}x{w}, got {value.shape}"
    )


class IsaacRenderer:
    def __init__(self, config, urdf, cache, *, mesh_files=None):
        installed = version("isaacsim")
        major, minor = (int(part) for part in installed.split(".")[:2])
        if major != 6 or minor < 1:
            raise RuntimeError(f"SceneFields SDG requires Isaac Sim >=6.1,<7; found {installed}")
        from isaacsim import SimulationApp

        self.config = config
        self.cache = Path(cache)
        self._mesh_files = mesh_files or {}
        self._mesh_paths = {}
        self._slot_sources = {}
        self.app = SimulationApp(
            {
                "headless": True,
                "renderer": config.get("renderer", "RayTracedLighting"),
                "fast_shutdown": False,
            }
        )
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

        self.rep, self.Gf, self.UsdGeom, self.Sdf = rep, Gf, UsdGeom, Sdf
        self.UsdShade = UsdShade
        context = omni.usd.get_context()
        context.new_stage()
        self.stage = context.get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.Xform.Define(self.stage, "/World")
        light = UsdLux.DomeLight.Define(self.stage, "/World/Light")
        light.CreateIntensityAttr(1000.0)
        self.light = light
        self.fill_lights = []
        if config.get("appearance", {}).get("fill_lighting", False):
            for name, angles, intensity in (
                ("Key", (25, -35, 10), 1500.0),
                ("Fill", (-40, 25, -20), 500.0),
            ):
                distant = UsdLux.DistantLight.Define(self.stage, "/World/" + name)
                distant.CreateIntensityAttr(intensity)
                distant.CreateAngleAttr(20.0)
                UsdGeom.Xformable(distant).AddRotateXYZOp().Set(Gf.Vec3f(*angles))
                self.fill_lights.append((distant, intensity))
        self.materials = []
        self.material_textures = []
        appearance = config.get("appearance", {})
        object_textures = [
            resolve_path(config, path) for path in appearance.get("object_textures", [])
        ]
        if appearance.get("random_materials", False):
            palette = np.random.default_rng(71829)
            for i in range(64):
                material = UsdShade.Material.Define(self.stage, f"/World/Materials/Object_{i}")
                shader = UsdShade.Shader.Define(self.stage, f"{material.GetPath()}/Shader")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(*palette.uniform(0.03, 0.85, 3))
                )
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                    float(palette.uniform(0.25, 0.85))
                )
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
                    float(palette.choice([0.0, 0.0, 0.5, 0.9]))
                )
                texture = object_textures[i % len(object_textures)] if object_textures else None
                if texture:
                    reader = UsdShade.Shader.Define(self.stage, f"{material.GetPath()}/UV")
                    reader.CreateIdAttr("UsdPrimvarReader_float2")
                    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                    tex = UsdShade.Shader.Define(self.stage, f"{material.GetPath()}/Texture")
                    tex.CreateIdAttr("UsdUVTexture")
                    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
                    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                        reader.ConnectableAPI(), "result"
                    )
                    shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                self.materials.append(material)
                self.material_textures.append(str(texture) if texture else None)
        env = config["environment"]
        self._box("/World/Table", env["table"]["size_m"], pose_matrix(env["table"].get("pose", {})))
        self.table_texture_paths = [
            resolve_path(config, path) for path in appearance.get("table_textures", [])
        ]
        if self.table_texture_paths or appearance.get("table_texture"):
            self._table_material(
                self.table_texture_paths[0]
                if self.table_texture_paths
                else resolve_path(config, appearance["table_texture"])
            )
        for fixed in env.get("fixed", []):
            path = "/World/Fixed_" + fixed["id"]
            transform = pose_matrix(fixed.get("pose", {}))
            if "primitive" in fixed:
                self._box(path, fixed["primitive"]["box_m"], transform)
            else:
                self._reference(
                    path, self._mesh_usd(resolve_path(config, fixed["mesh"])), transform
                )
        self.joint_ops = {}
        if urdf is not None:
            robot = UsdGeom.Xform.Define(self.stage, "/World/Robot")
            robot.GetPrim().GetReferences().AddReference(str(self._robot_usd(urdf)))
            self._transform(robot.GetPrim(), pose_matrix(config["robot"].get("base_pose", {})))
            # Poses are already collision-checked by cuRobo. Render them as authored
            # static geometry; simulator dynamics must not alter the saved state.
            for prim in self.stage.Traverse():
                if str(prim.GetPath()).startswith("/World/Robot/"):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                    if prim.IsA(UsdPhysics.Joint):
                        UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
            links = {}
            for prim in self.stage.Traverse():
                if str(prim.GetPath()).startswith("/World/Robot/"):
                    links.setdefault(prim.GetName(), prim)
            for joint in ET.parse(urdf).getroot().iter("joint"):
                if joint.attrib["type"] == "fixed":
                    continue
                child = joint.find("child").attrib["link"]
                if child not in links:
                    raise ValueError(f"Importer lost URDF link {child}")
                xform = UsdGeom.Xformable(links[child])
                translation = self._op(xform, UsdGeom.XformOp.TypeTranslate)
                orientation = self._op(xform, UsdGeom.XformOp.TypeOrient)
                axis = joint.find("axis")
                direction = np.array(
                    [
                        float(v)
                        for v in (axis.get("xyz", "1 0 0") if axis is not None else "1 0 0").split()
                    ]
                )
                direction /= np.linalg.norm(direction)
                self.joint_ops[joint.attrib["name"]] = (
                    joint.attrib["type"],
                    direction,
                    translation,
                    orientation,
                    translation.Get()
                    or (
                        Gf.Vec3d(0)
                        if translation.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                        else Gf.Vec3f(0)
                    ),
                    orientation.Get()
                    or (
                        Gf.Quatd(1)
                        if orientation.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                        else Gf.Quatf(1)
                    ),
                )
        self.robot_link_materials = {}
        for index, (link, palette) in enumerate(appearance.get("robot_link_colors", {}).items()):
            matches = [
                prim
                for prim in self.stage.Traverse()
                if str(prim.GetPath()).startswith("/World/Robot/") and prim.GetName() == link
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one robot link for color randomization: {link}")
            material = UsdShade.Material.Define(self.stage, f"/World/Materials/RobotLink_{index}")
            shader = UsdShade.Shader.Define(self.stage, f"{material.GetPath()}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            color_input = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(matches[0]).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            self.robot_link_materials[link] = (color_input, list(palette.items()))
        self.rigs = {}
        for camera_index, camera in enumerate(config["cameras"]):
            h, w = camera["resolution_hw"]
            eyes = {}
            for eye in ["left", "right"] if camera["kind"] == "stereo" else ["left"]:
                path = f"/World/Cameras/rig_{camera_index}_{eye}"
                cam = UsdGeom.Camera.Define(self.stage, path)
                k = camera_intrinsics(camera)
                focal = 24.0
                cam.CreateFocalLengthAttr(focal)
                cam.CreateHorizontalApertureAttr(w / k[0, 0] * focal)
                cam.CreateVerticalApertureAttr(h / k[1, 1] * focal)
                cam.CreateHorizontalApertureOffsetAttr(((w - 1) / 2 - k[0, 2]) * focal / k[0, 0])
                cam.CreateVerticalApertureOffsetAttr((k[1, 2] - (h - 1) / 2) * focal / k[1, 1])
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
                product = rep.create.render_product(path, (w, h))
                annotation = {}
                names = (
                    ("rgb", "distance_to_image_plane", "instance_id_segmentation_fast")
                    if eye == "left"
                    else ("rgb",)
                )
                for name in names:
                    args = (
                        {"init_params": {"colorize": False}}
                        if name == "instance_id_segmentation_fast"
                        else {}
                    )
                    annotator = rep.AnnotatorRegistry.get_annotator(name, **args)
                    annotator.attach([product])
                    annotation[name] = annotator
                eyes[eye] = (cam, annotation)
            self.rigs[camera["id"]] = (camera, eyes)
        # Stable roots own the physical slots. Inactive mesh references are
        # removed before capture instead of relying only on parent visibility.
        maximum = int(config.get("objects", {}).get("count_range", [0, 16])[1])
        self.object_slots = {}
        for identifier in range(1, maximum + 1):
            path = f"/World/Object_{identifier}"
            prim = UsdGeom.Xform.Define(self.stage, path).GetPrim()
            UsdGeom.Xform.Define(self.stage, path + "/Asset")
            UsdGeom.Imageable(prim).MakeInvisible()
            self.object_slots[identifier] = prim

    def _op(self, xform, kind):
        for op in xform.GetOrderedXformOps():
            if op.GetOpType() == kind:
                return op
        if kind == self.UsdGeom.XformOp.TypeTranslate:
            return xform.AddTranslateOp()
        if kind == self.UsdGeom.XformOp.TypeOrient:
            return xform.AddOrientOp()
        raise ValueError("Unsupported joint transform operation")

    def _transform(self, prim, transform, scale=1.0):
        xform = self.UsdGeom.Xformable(prim)
        matrix = np.asarray(transform).copy()
        matrix[:3, :3] *= scale
        ops = xform.GetOrderedXformOps()
        if len(ops) == 1 and ops[0].GetOpType() == self.UsdGeom.XformOp.TypeTransform:
            op = ops[0]
        else:
            xform.ClearXformOpOrder()
            op = xform.AddTransformOp()
        op.Set(self.Gf.Matrix4d(matrix.T.tolist()))

    def _box(self, path, size, transform):
        cube = self.UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        matrix = transform.copy()
        matrix[:3, :3] = matrix[:3, :3] @ np.diag(size)
        self._transform(cube.GetPrim(), matrix)

    def _reference(self, path, source, transform, scale=1.0):
        prim = self.UsdGeom.Xform.Define(self.stage, path).GetPrim()
        asset = self.UsdGeom.Xform.Define(self.stage, path + "/Asset").GetPrim()
        asset.GetReferences().AddReference(str(source))
        self._transform(prim, transform, scale)
        return prim

    def _table_material(self, texture):
        shade, sdf = self.UsdShade, self.Sdf
        self.stage.RemovePrim("/World/Table")
        mesh = self.UsdGeom.Mesh.Define(self.stage, "/World/Table")
        mesh.CreatePointsAttr(
            [
                (-0.5, -0.5, -0.5),
                (0.5, -0.5, -0.5),
                (0.5, 0.5, -0.5),
                (-0.5, 0.5, -0.5),
                (-0.5, -0.5, 0.5),
                (0.5, -0.5, 0.5),
                (0.5, 0.5, 0.5),
                (-0.5, 0.5, 0.5),
            ]
        )
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(
            [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
        )
        mesh.CreateSubdivisionSchemeAttr("none")
        uv = self.UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        )
        uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
        table = self.config["environment"]["table"]
        transform = pose_matrix(table.get("pose", {}))
        transform[:3, :3] = transform[:3, :3] @ np.diag(table["size_m"])
        self._transform(mesh.GetPrim(), transform)
        material = shade.Material.Define(self.stage, "/World/Materials/Table")
        shader = shade.Shader.Define(self.stage, "/World/Materials/Table/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", sdf.ValueTypeNames.Float).Set(0.65)
        self.table_roughness_input = shader.GetInput("roughness")
        reader = shade.Shader.Define(self.stage, "/World/Materials/Table/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", sdf.ValueTypeNames.Token).Set("st")
        tex = shade.Shader.Define(self.stage, "/World/Materials/Table/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", sdf.ValueTypeNames.Asset).Set(str(texture))
        self.table_texture_input = tex.GetInput("file")
        tex.CreateInput("sourceColorSpace", sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        shader.CreateInput("diffuseColor", sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), "rgb"
        )
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        shade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def _run_async(self, coro):
        future = asyncio.ensure_future(coro)
        while not future.done():
            self.app.update()
        return future.result()

    def _mesh_usd(self, path):
        path = Path(path).resolve()
        if path in self._mesh_paths:
            return self._mesh_paths[path]
        if path.suffix.lower() in {".usd", ".usda", ".usdc"}:
            self._mesh_paths[path] = path
            return path
        identity = self._mesh_files.get(str(path)) or asset_files(path)
        directory = self.cache / "usd"
        directory.mkdir(parents=True, exist_ok=True)
        for record in sorted(directory.glob("mesh_*.json")):
            output = record.with_suffix(".usd")
            if output.is_file() and json.loads(record.read_text()) == identity:
                self._mesh_paths[path] = output
                return output
        index = 0
        while any(directory.glob(f"mesh_{index:06d}.*")):
            index += 1
        output = directory / f"mesh_{index:06d}.usd"

        async def convert():
            import omni.kit.asset_converter

            context = omni.kit.asset_converter.AssetConverterContext()
            context.ignore_animations = True
            context.ignore_camera = True
            context.ignore_light = True
            context.merge_all_meshes = False
            context.use_meter_as_world_unit = True
            task = omni.kit.asset_converter.get_instance().create_converter_task(
                str(path), str(output), None, context
            )
            return await task.wait_until_finished()

        if not self._run_async(convert()):
            raise ValueError(f"Mesh-to-USD conversion failed: {path}")
        from scenefields.data import atomic_json

        atomic_json(output.with_suffix(".json"), identity)
        self._mesh_paths[path] = output
        return output

    def _robot_usd(self, urdf):
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        directory = self.cache / "robot_usd"
        directory.mkdir(exist_ok=True)
        configuration = URDFImporterConfig(
            urdf_path=str(urdf),
            usd_path=str(directory),
            merge_fixed_joints=False,
            merge_mesh=False,
            fix_base=True,
            collision_from_visuals=False,
            collision_type="Convex Hull",
            allow_self_collision=False,
        )
        output = Path(URDFImporter(configuration).import_urdf())
        if not output.is_file():
            raise RuntimeError(f"Isaac URDF import produced no USD: {output}")
        return output

    def render(self, objects, joints, rng):
        """Render one camera sample, including preparation of a new arrangement."""
        self.prepare_scene(objects, joints, rng)
        return self.capture(objects, rng)

    def prepare_scene(self, objects, joints, rng):
        """Update geometry and appearance once, before sampling camera poses."""
        self._geometry_validity = {}
        self.scene_appearance = {"objects": []}
        for link, (color_input, palette) in self.robot_link_materials.items():
            name, rgb = palette[int(rng.integers(len(palette)))]
            color_input.Set(self.Gf.Vec3f(*rgb))
            self.scene_appearance.setdefault("robot_link_colors", {})[link] = {
                "name": name,
                "rgb": rgb,
            }
        for fixed in self.config.get("environment", {}).get("fixed", []):
            if "visibility_probability" not in fixed:
                continue
            visible = bool(rng.random() < fixed["visibility_probability"])
            prim = self.stage.GetPrimAtPath("/World/Fixed_" + fixed["id"])
            imageable = self.UsdGeom.Imageable(prim)
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()
            self.scene_appearance.setdefault("fixed_visibility", {})[fixed["id"]] = visible
        active = {obj["scene_instance_id"] for obj in objects}
        for identifier, prim in self.object_slots.items():
            if identifier not in active:
                self.UsdGeom.Imageable(prim).MakeInvisible()
                if identifier in self._slot_sources:
                    asset = self.stage.GetPrimAtPath(str(prim.GetPath()) + "/Asset")
                    asset.GetReferences().ClearReferences()
                    del self._slot_sources[identifier]
        # Finish conversion before changing the captured scene.
        sources = {obj["source_path"]: self._mesh_usd(obj["source_path"]) for obj in objects}
        for obj in objects:
            prim = self.object_slots[obj["scene_instance_id"]]
            asset = self.stage.GetPrimAtPath(str(prim.GetPath()) + "/Asset")
            source = str(sources[obj["source_path"]])
            if self._slot_sources.get(obj["scene_instance_id"]) != source:
                asset.GetReferences().SetReferences([self.Sdf.Reference(source)])
                self._slot_sources[obj["scene_instance_id"]] = source
            self._transform(
                prim, np.asarray(obj["T_world_from_object"]), obj["unit_scale"] * obj["scale"]
            )
            self.UsdGeom.Imageable(prim).MakeVisible()
            if self.materials:
                index = int(rng.integers(len(self.materials)))
                self.UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    self.materials[index],
                    self.UsdShade.Tokens.strongerThanDescendants,
                )
                self.scene_appearance["objects"].append(
                    {
                        "scene_instance_id": obj["scene_instance_id"],
                        "material_index": index,
                        "texture": self.material_textures[index],
                    }
                )
        if getattr(self, "table_texture_paths", []):
            texture = self.table_texture_paths[int(rng.integers(len(self.table_texture_paths)))]
            roughness = float(rng.uniform(0.35, 0.9))
            self.table_texture_input.Set(str(texture))
            self.table_roughness_input.Set(roughness)
            self.scene_appearance.update(table_texture=str(texture), table_roughness=roughness)
        for name, value in joints.items():
            if name not in self.joint_ops:
                continue
            kind, axis, translate, orient, base_translate, base_orient = self.joint_ops[name]
            if kind in {"revolute", "continuous"}:
                rotate = self.Gf.Rotation(self.Gf.Vec3d(*axis), float(np.rad2deg(value))).GetQuat()
                orient.Set(base_orient * type(base_orient)(rotate))
            else:
                translate.Set(
                    base_translate
                    + type(base_translate)(
                        base_orient.Transform(type(base_orient.GetImaginary())(*(axis * value)))
                    )
                )
        if self.config.get("appearance", {}).get("lighting") == "randomized":
            for light, intensity in self.fill_lights:
                light.GetIntensityAttr().Set(float(intensity * rng.uniform(0.7, 1.3)))
            appearance = self.config["appearance"]
            self.light.GetIntensityAttr().Set(
                float(rng.uniform(*appearance.get("dome_intensity_range", [500, 1500])))
            )
            hdris = appearance.get("hdris", [])
            if hdris:
                hdri = str(resolve_path(self.config, hdris[int(rng.integers(len(hdris)))]))
                self.light.CreateTextureFileAttr(hdri)
                self.light.CreateTextureFormatAttr("latlong")
                angle = float(rng.uniform(-np.pi, np.pi))
                self.scene_appearance.update(
                    hdri=hdri,
                    hdri_rotation_rad=angle,
                    dome_intensity=float(self.light.GetIntensityAttr().Get()),
                )
                self._transform(
                    self.light.GetPrim(),
                    pose_matrix({"quaternion_wxyz": [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]}),
                )

    def capture(self, objects, rng):
        """Randomize configured cameras and capture the existing arrangement."""
        calibrations = {}
        from .camera import sample_camera_pose

        for rig, (camera, eyes) in self.rigs.items():
            matrix = sample_camera_pose(camera, rng)
            calibrations[rig] = {}
            for eye, (cam, _) in eyes.items():
                optical = matrix.copy()
                if eye == "right":
                    optical[:3, 3] += optical[:3, 0] * camera["baseline_m"]
                self._transform(cam.GetPrim(), optical @ np.diag([1, -1, -1, 1]))
                calibrations[rig][eye] = optical.astype(np.float32)
        for attempt in range(3):
            self.rep.orchestrator.step(rt_subframes=int(self.config.get("rt_subframes", 64)))
            try:
                return self._read_views(objects, calibrations)
            except UnlabelledGeometryError as exc:
                if attempt == 2:
                    if exc.diagnostic is not None:
                        root = self.cache / "annotation_failures"
                        root.mkdir(exist_ok=True)
                        path = root / str(time.time_ns())
                        report = {
                            **getattr(self, "capture_context", {}),
                            **exc.diagnostic,
                            "error": str(exc),
                        }
                        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
                        np.savez_compressed(path.with_suffix(".npz"), **exc.arrays)
                        print(
                            json.dumps({"phase": "annotation_failure", "diagnostic": str(path)}),
                            flush=True,
                        )
                    raise
                print(
                    json.dumps(
                        {"phase": "annotation_retry", "attempt": attempt + 1, "error": str(exc)}
                    ),
                    flush=True,
                )

    def _geometry_masks(self, labels, paths, objects):
        """Merge visible leaf meshes into their explicitly owned scene entities."""
        lookup = {obj["scene_instance_id"]: obj for obj in objects}
        ids, inverse = np.unique(labels, return_inverse=True)
        semantic_ids = np.zeros(len(ids), np.uint8)
        physical_ids = np.zeros(len(ids), np.uint16)
        invalid = []
        for index, identifier in enumerate(ids):
            path = paths.get(str(int(identifier)), paths.get(int(identifier), ""))
            parts = str(path).split("/", 3)
            if len(parts) < 3 or parts[1] != "World":
                continue
            root = parts[2]
            slot = None
            if root == "Robot":
                category = 1
            elif root == "Table" or root.startswith("Fixed_"):
                category = 3
            elif root.startswith("Object_") and root[7:].isdigit():
                slot = int(root[7:])
                category = 2 if slot in lookup else 0
            else:
                category = 0
            if path not in self._geometry_validity:
                prim = self.stage.GetPrimAtPath(path)
                self._geometry_validity[path] = bool(prim) and (
                    self.UsdGeom.Imageable(prim).ComputeVisibility()
                    != self.UsdGeom.Tokens.invisible
                )
            if not category or not self._geometry_validity[path]:
                invalid.append(
                    {
                        "path": path,
                        "active_object": slot in lookup if slot else None,
                        "exists_and_visible_in_stage": self._geometry_validity[path],
                    }
                )
                continue
            semantic_ids[index] = category
            if slot is not None:
                physical_ids[index] = slot
        semantic = semantic_ids[inverse].reshape(labels.shape)
        physical_mask = physical_ids[inverse].reshape(labels.shape)
        instance = np.zeros(labels.shape, np.uint16)
        physical = {}
        categories = {}
        for slot in np.unique(physical_mask):
            if slot:
                local_id = len(physical) + 1
                instance[physical_mask == slot] = local_id
                physical[local_id] = int(slot)
                categories[local_id] = lookup[int(slot)]["category_id"]
        return semantic, instance, physical, categories, invalid

    def _read_views(self, objects, calibrations):
        views = {}
        for rig, (camera, eyes) in self.rigs.items():
            annotations = eyes["left"][1]
            hw = tuple(camera["resolution_hw"])
            rgb = annotation_array(
                annotations["rgb"].get_data(),
                hw,
                f"{rig} left RGB",
                color=True,
            )
            depth = annotation_array(
                annotations["distance_to_image_plane"].get_data(),
                hw,
                f"{rig} depth",
            ).astype(np.float32)
            segmentation = annotations["instance_id_segmentation_fast"].get_data()
            labels = annotation_array(segmentation, hw, f"{rig} instance IDs")
            semantic, instance, physical, categories, invalid = self._geometry_masks(
                labels, segmentation["info"]["idToLabels"], objects
            )
            valid = np.isfinite(depth) & (depth > 0)
            missing = valid & (semantic == 0)
            if missing.any():
                raise UnlabelledGeometryError(
                    f"Unlabelled rendered geometry in rig {rig}: {int(missing.sum())} pixels",
                    diagnostic={
                        "rig": rig,
                        "expected_object_ids": sorted(obj["scene_instance_id"] for obj in objects),
                        "id_to_prim_paths": segmentation["info"]["idToLabels"],
                        "invalid_prim_paths": invalid,
                        "missing_pixel_count": int(missing.sum()),
                        "missing_label_counts": {
                            str(int(i)): int((missing & (labels == i)).sum())
                            for i in np.unique(labels[missing])
                        },
                    },
                    arrays={"rgb": rgb, "depth": depth, "labels": labels, "missing": missing},
                )
            depth = np.where(valid, depth, 0).astype(np.float32)
            k = camera_intrinsics(camera).astype(np.float32)
            view = {
                "rgb_left": rgb,
                "depth_left": depth,
                "depth_valid": valid,
                "semantic_mask": semantic,
                "object_instance_mask": instance,
                "robot_mask_left": (semantic == 1).astype(np.uint8),
                "instances": instance_annotations(instance, physical, categories),
                "calibration/K_left": k,
                "calibration/T_world_from_left": calibrations[rig]["left"],
            }
            if "right" in eyes:
                raw = eyes["right"][1]["rgb"].get_data()
                view["rgb_right"] = annotation_array(raw, hw, f"{rig} right RGB", color=True)
                view.update(
                    disparity_left=np.where(
                        valid, k[0, 0] * camera["baseline_m"] / np.maximum(depth, 1e-8), 0
                    ).astype(np.float32),
                    disparity_valid=valid,
                    **{
                        "calibration/K_right": k,
                        "calibration/T_world_from_right": calibrations[rig]["right"],
                        "calibration/baseline_m": np.asarray(camera["baseline_m"], np.float32),
                    },
                )
            views[rig] = view
        return views

    def close(self):
        self.app.close()
