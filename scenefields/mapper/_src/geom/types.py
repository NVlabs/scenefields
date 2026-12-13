# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapper-owned mesh and voxel-grid result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from scenefields.mapper._src.types.pose import Pose
from scenefields.mapper._src.util.logging import log_and_raise


class _ArrayTextureImage:
    """Minimal image wrapper for trimesh texture export."""

    format: Optional[str] = None

    def __init__(self, image: np.ndarray) -> None:
        """Create a texture image wrapper from a uint8 image of shape ``[H, W, C]``."""
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim == 2:
            self._image = np.ascontiguousarray(image)
            self.mode = "L"
        elif image.ndim == 3 and image.shape[2] == 1:
            self._image = np.ascontiguousarray(image[..., 0])
            self.mode = "L"
        elif image.ndim == 3 and image.shape[2] == 3:
            self._image = np.ascontiguousarray(image)
            self.mode = "RGB"
        elif image.ndim == 3 and image.shape[2] == 4:
            self._image = np.ascontiguousarray(image)
            self.mode = "RGBA"
        else:
            log_and_raise(
                "Texture image must have shape [H, W], [H, W, 1], [H, W, 3], "
                + "or [H, W, 4]"
            )

        self.height = int(self._image.shape[0])
        self.width = int(self._image.shape[1])
        self.size = (self.width, self.height)

    def __array__(
        self, dtype: Optional[np.dtype] = None, copy: Optional[bool] = None
    ) -> np.ndarray:
        """Return the backing image as a numpy array."""
        image = self._image
        if dtype is not None:
            image = image.astype(dtype, copy=False)
        if copy:
            image = image.copy()
        return image

    def tobytes(self) -> bytes:
        """Return raw image bytes."""
        return self._image.tobytes()

    def convert(self, mode: str) -> "_ArrayTextureImage":
        """Convert the image to an RGB or RGBA channel layout."""
        if mode == self.mode:
            return _ArrayTextureImage(self._image)
        if mode == "RGB":
            if self.mode == "L":
                return _ArrayTextureImage(np.repeat(self._image[..., None], 3, axis=2))
            if self.mode == "RGBA":
                return _ArrayTextureImage(self._image[..., :3])
        if mode == "RGBA":
            if self.mode == "L":
                rgb_image = np.repeat(self._image[..., None], 3, axis=2)
                alpha = np.full(self._image.shape + (1,), 255, dtype=np.uint8)
                return _ArrayTextureImage(np.concatenate((rgb_image, alpha), axis=2))
            if self.mode == "RGB":
                alpha = np.full(self._image.shape[:2] + (1,), 255, dtype=np.uint8)
                return _ArrayTextureImage(np.concatenate((self._image, alpha), axis=2))
        log_and_raise("Texture image conversion to " + mode + " is not supported")

    def save(self, fp: Any, format: Optional[str] = None) -> None:
        """Save the image as PNG bytes to a path or writable file object."""
        from PIL import Image

        if format is not None and format.lower() != "png":
            log_and_raise("Only PNG texture export is supported for array-backed textures")
        Image.fromarray(self._image).save(fp, format="PNG")


@dataclass
class Mesh:
    """Triangle mesh, with optional vertex colors and texture atlas."""

    name: str
    vertices: torch.Tensor | np.ndarray | None = None
    faces: torch.Tensor | np.ndarray | None = None
    vertex_colors: torch.Tensor | np.ndarray | None = None
    vertex_normals: torch.Tensor | np.ndarray | None = None
    texture_uvs: torch.Tensor | np.ndarray | None = None
    texture_image: torch.Tensor | np.ndarray | None = None
    pose: list[float] | None = None
    face_colors: torch.Tensor | np.ndarray | None = None
    file_path: str | None = None
    scale: list[float] | None = None

    def to_cpu(self) -> Mesh:
        """Move mesh buffers to CPU for conversion or export."""
        for field in (
            "vertices", "faces", "vertex_colors", "vertex_normals",
            "texture_uvs", "texture_image", "face_colors",
        ):
            value = getattr(self, field)
            if isinstance(value, torch.Tensor):
                setattr(self, field, value.detach().cpu())
        return self

    def get_trimesh_mesh(
        self,
        process: bool = True,
        process_color: bool = True,
        transform_with_pose: bool = False,
    ):
        """Convert to trimesh, loading it only when this conversion is requested."""
        import trimesh

        if self.file_path is not None:
            mesh = trimesh.load(self.file_path, process=process, force="mesh")
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            if process_color and isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
                mesh.visual = mesh.visual.to_color()
            if self.scale is not None:
                mesh.vertices = np.ravel(self.scale) * mesh.vertices
        else:
            self.to_cpu()
            mesh = trimesh.Trimesh(
                vertices=self.vertices,
                faces=self.faces,
                vertex_colors=self.vertex_colors,
                vertex_normals=self.vertex_normals,
                face_colors=self.face_colors,
                process=process,
            )
            if self.texture_uvs is not None and self.texture_image is not None:
                image = _ArrayTextureImage(np.asarray(self.texture_image))
                material = trimesh.visual.material.SimpleMaterial(
                    image=image,
                    diffuse=[255, 255, 255, 255],
                )
                mesh.visual = trimesh.visual.texture.TextureVisuals(
                    uv=np.asarray(self.texture_uvs), material=material
                )
        if transform_with_pose and self.pose is not None:
            pose = Pose.from_list(self.pose, device="cpu")
            mesh.apply_transform(pose.get_matrix()[0].numpy())
        return mesh

    def save_as_mesh(self, file_path: str, transform_with_pose: bool = False) -> None:
        """Export the mesh to a format supported by trimesh."""
        has_texture = self.texture_uvs is not None and self.texture_image is not None
        self.get_trimesh_mesh(
            process=not has_texture,
            transform_with_pose=transform_with_pose,
        ).export(file_path)

    def get_mesh_data(self, process: bool = True):
        """Return vertices and triangle faces for compatible scene consumers."""
        if self.file_path is not None:
            mesh = self.get_trimesh_mesh(process=process)
            return np.asarray(mesh.vertices), np.asarray(mesh.faces)
        if self.vertices is None or self.faces is None:
            raise ValueError("mesh requires vertices and faces or a file path")
        return self.vertices, self.faces


@dataclass
class VoxelGrid:
    """Dense ESDF output in ``(nx, ny, nz)`` order."""

    name: str
    pose: list[float]
    dims: list[float]
    voxel_size: float
    feature_tensor: torch.Tensor
    feature_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        self.feature_dtype = self.feature_tensor.dtype

    def get_grid_shape(self) -> tuple[list[int], list[float], list[float]]:
        shape = [round(dim / self.voxel_size) for dim in self.dims]
        low = [-dim / 2 for dim in self.dims]
        high = [dim / 2 for dim in self.dims]
        return shape, low, high
