# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect saved perception or pipeline masks, boxes, and RGB-D points in Viser."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .rgbd import demo_rgbd, load_rgbd, show_rgbd, wait_for_viewer
else:
    from rgbd import demo_rgbd, load_rgbd, show_rgbd, wait_for_viewer


def overlay(data, threshold=0.5):
    """Overlay the first prediction's object/robot masks and normalized XYXY boxes."""
    rgb = np.asarray(data["rgb_left"])
    height, width = rgb.shape[:2]
    result = rgb.astype(float)
    for name, color in (("object", (40, 210, 110)), ("robot", (240, 70, 70))):
        key = f"mask_{name}"
        if key in data:
            probabilities = np.asarray(data[key]).reshape(-1, height, width)
            mask = np.any(probabilities >= threshold, axis=0)
            result[mask] = 0.55 * result[mask] + 0.45 * np.array(color)
    image = Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    if "object_boxes" in data and "object_valid" in data:
        boxes = np.asarray(data["object_boxes"])[0]
        valid = np.asarray(data["object_valid"])[0].astype(bool)
        for index in np.flatnonzero(valid):
            box = boxes[index] * [width, height, width, height]
            if not np.isfinite(box).all() or np.any(box[2:] < box[:2]):
                continue
            draw.rectangle(tuple(box), outline=(255, 220, 40), width=2)
            draw.text((box[0], box[1]), f"object {index}", fill=(255, 220, 40))
    return np.array(image)


def demo_predictions():
    rgb, depth, k, transform = demo_rgbd()
    y, x = np.indices(depth.shape)
    return dict(
        rgb_left=rgb, depth=depth, K=k, T=transform,
        mask_object=(((x - 55) ** 2 + (y - 60) ** 2) < 25**2)[None, None],
        mask_robot=((x > 110) & (y > 35))[None, None],
        object_boxes=np.array([[[30/160, 35/120, 80/160, 85/120]]]),
        object_valid=np.array([[True]]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="One prediction NPZ from perception/infer.py or pipelines/infer_and_map.py")
    inputs.add_argument("--demo", action="store_true", help="Synthetic overlays; no model needed")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--seconds", type=float, default=0, help="Auto-close; default waits for Ctrl-C")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between zero and one")
    if args.seconds < 0 or not np.isfinite(args.seconds):
        parser.error("--seconds must be finite and nonnegative")
    if args.demo:
        data = demo_predictions()
    else:
        with np.load(args.input, allow_pickle=False) as saved:
            data = {name: saved[name] for name in saved.files}
    annotated = overlay(data, args.threshold)

    import viser

    server = viser.ViserServer(host=args.host, port=args.port)
    try:
        server.gui.add_image(annotated, label="Objects (green), robot (red), boxes (yellow)")
        server.gui.add_markdown("Saved predictions only; this viewer does not run inference.")
        if "K" in data and ("depth_m" in data or "depth" in data):
            frame = demo_rgbd() if args.demo else load_rgbd(args.input)
            # Reuse the same RGB-D example, colored by the mask overlay.
            show_rgbd(server, annotated, *frame[1:])
        else:
            server.gui.add_markdown("No calibrated metric depth; showing the 2D prediction only.")
    except BaseException:
        server.stop()
        raise
    wait_for_viewer(server, args.seconds)


if __name__ == "__main__":
    main()
