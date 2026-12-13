# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""View an RGB-D NPZ or a synthetic surface in Viser; no inference or GPU needed."""

import argparse
import time
from pathlib import Path

import numpy as np


def demo_rgbd():
    """A synthetic curved surface in an OpenCV optical camera frame, in meters."""
    y, x = np.indices((120, 160))
    rgb = np.stack((x * 255 // 159, y * 255 // 119, np.full_like(x, 160)), -1)
    depth = 1.0 + 0.15 * np.sin(x / 20) * np.cos(y / 20)
    k = np.array([[140, 0, 79.5], [0, 140, 59.5], [0, 0, 1]], dtype=float)
    return rgb.astype(np.uint8), depth, k, np.eye(4)


def load_rgbd(path):
    """Read either a compact RGB-D NPZ or infer_and_map.py's prediction NPZ."""
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb_left"]
        depth = data["depth_m"] if "depth_m" in data else data["depth"]
        # Prediction tensors have leading batch/channel dimensions [1,1,H,W].
        while depth.ndim > 2 and depth.shape[0] == 1:
            depth = depth[0]
        if "depth_valid" in data:
            valid = data["depth_valid"].reshape(depth.shape)
            depth = np.where(valid, depth, 0)
        return rgb, depth, data["K"], data["T"] if "T" in data else np.eye(4)


def point_cloud(rgb, depth, k, transform, stride=2, max_depth=5.0):
    """Unproject optical Z depth and transform it with T_world_from_camera."""
    rgb, depth, k, transform = map(np.asarray, (rgb, depth, k, transform))
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB [H,W,3] and metric depth [H,W]")
    if (k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("K must be finite pinhole intrinsics with positive focal lengths")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)):
        raise ValueError("T must be a finite rigid T_world_from_camera transform")
    if stride < 1 or not np.isfinite(max_depth) or max_depth <= 0:
        raise ValueError("stride and max_depth must be positive")
    y, x = np.indices(depth.shape)
    z = depth[::stride, ::stride]
    pixels = np.stack((x[::stride, ::stride], y[::stride, ::stride], np.ones_like(z)), -1)
    rays = pixels @ np.linalg.inv(k).T
    points = rays * z[..., None]
    valid = np.isfinite(z) & (z > 0) & (z <= max_depth)
    points = points[valid] @ transform[:3, :3].T + transform[:3, 3]
    return points.astype(np.float32), rgb[::stride, ::stride][valid]


def show_rgbd(server, rgb, depth, k, transform, stride=2, max_depth=5.0):
    import viser.transforms as vtf

    points, colors = point_cloud(rgb, depth, k, transform, stride, max_depth)
    cloud = server.scene.add_point_cloud(
        "/points", points=points, colors=colors, point_size=0.005
    )
    server.scene.add_frame(
        "/camera", position=transform[:3, 3],
        wxyz=vtf.SO3.from_matrix(transform[:3, :3]).wxyz, axes_length=0.15,
    )
    server.gui.add_image(rgb, label="RGB")
    visible = server.gui.add_checkbox("Show points", initial_value=True)

    @visible.on_update
    def _(_event):
        cloud.visible = visible.value

    server.gui.add_markdown(f"**{len(points):,} points**. Depth and world coordinates are meters.")
    return cloud


def wait_for_viewer(server, seconds=0):
    try:
        end = time.monotonic() + seconds if seconds else float("inf")
        while time.monotonic() < end:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="NPZ with rgb_left, depth/depth_m, K, optional T")
    inputs.add_argument("--demo", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--seconds", type=float, default=0, help="Auto-close; default waits for Ctrl-C")
    args = parser.parse_args()
    if args.stride < 1 or args.max_depth <= 0 or not np.isfinite(args.max_depth):
        parser.error("--stride and --max-depth must be positive")
    if args.seconds < 0 or not np.isfinite(args.seconds):
        parser.error("--seconds must be finite and nonnegative")

    import viser

    frame = demo_rgbd() if args.demo else load_rgbd(args.input)
    # Validate before starting the server, so malformed inputs do not leave one running.
    point_cloud(*frame, args.stride, args.max_depth)
    server = viser.ViserServer(host=args.host, port=args.port)
    try:
        show_rgbd(server, *frame, args.stride, args.max_depth)
    except BaseException:
        server.stop()
        raise
    wait_for_viewer(server, args.seconds)


if __name__ == "__main__":
    main()
