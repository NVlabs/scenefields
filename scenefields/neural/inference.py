# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RGB object/robot segmentation with optional robot sphere priors."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from scenefields.perception import OBJECT_CAPACITY

from ._image import image_tensor
from .checkpoint import load_shared_checkpoint


def sphere_prompt(value, rgb):
    shape = (rgb.shape[0], rgb.shape[-2] // 2, rgb.shape[-1] // 2)
    if value is None:
        return None
    value = torch.as_tensor(value, device=rgb.device)
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.shape != shape:
        raise ValueError(f"Sphere prompt must have shape {shape}")
    if not torch.isfinite(value).all() or value.min() < 0:
        raise ValueError("Sphere prompt must be finite and nonnegative")
    return (value > 0).float()


def paste_masks(logits, crops, image_hw):
    """Paste probabilities using inverse pixel-center crop coordinates."""
    b, k, r, _ = logits.shape
    h, w = image_hw
    y = (torch.arange(h, device=logits.device) + 0.5) / h
    x = (torch.arange(w, device=logits.device) + 0.5) / w
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    size = (crops[..., 2:] - crops[..., :2]).clamp_min(1e-6)
    gx = (xx - crops[..., 0, None, None]) / size[..., 0, None, None] * 2 - 1
    gy = (yy - crops[..., 1, None, None]) / size[..., 1, None, None] * 2 - 1
    grid = torch.stack((gx, gy), -1).flatten(0, 1)
    return F.grid_sample(
        logits.float().sigmoid().reshape(b * k, 1, r, r),
        grid,
        padding_mode="zeros",
        align_corners=False,
    ).reshape(b, k, h, w)


class SegmentationPredictor:
    def __init__(
        self,
        checkpoint=None,
        *,
        robot,
        model=None,
        device="cpu",
        score_threshold=0.5,
        max_objects=OBJECT_CAPACITY,
    ):
        if checkpoint is not None and model is not None:
            raise ValueError("Supply a seg checkpoint or model, not both")
        self.model = (
            load_shared_checkpoint(checkpoint, robot=robot, device=device)[0]
            if model is None
            else model.to(device).eval()
        )
        if self.model.robot != robot:
            raise ValueError("Selected robot differs from the supplied model")
        self.device = device
        if not 0 <= score_threshold <= 1 or not 1 <= max_objects <= OBJECT_CAPACITY:
            raise ValueError(f"Invalid score threshold or object capacity (1..{OBJECT_CAPACITY})")
        self.score_threshold, self.max_objects = score_threshold, max_objects

    @torch.inference_mode()
    def __call__(
        self,
        left,
        *,
        robot_sphere=None,
        calibration=None,
        robot_geometry=None,
        joints=None,
        T_world_from_robot=None,
    ):
        rgb = image_tensor(left, self.device)
        if robot_geometry is not None:
            if robot_sphere is not None or joints is None or calibration is None or len(rgb) != 1:
                raise ValueError(
                    "Robot geometry needs one image, joints/calibration and no supplied prior"
                )
            robot_sphere = robot_geometry.sphere_mask(
                joints,
                calibration["K"],
                calibration["T_world_from_camera_optical"],
                tuple(rgb.shape[-2:]),
                T_world_from_robot=T_world_from_robot,
            )
            robot_sphere = F.interpolate(
                torch.as_tensor(robot_sphere, device=rgb.device)[None, None].float(),
                size=tuple(x // 2 for x in rgb.shape[-2:]),
                mode="nearest",
            )[:, 0]
        rp = sphere_prompt(robot_sphere, rgb)
        core = self.model.forward_core(rgb, rp)
        return self.decode(rgb, rp, core)

    @torch.inference_mode()
    def decode(self, rgb, rp, core):
        logits, candidates = core[3:5]
        scores = logits.sigmoid()[..., 0]
        boxes = candidates.new_zeros((len(rgb), self.max_objects, 4))
        object_scores = scores.new_zeros((len(rgb), self.max_objects))
        valid = torch.zeros_like(object_scores, dtype=torch.bool)
        for batch in range(len(rgb)):
            eligible = torch.nonzero(scores[batch] >= self.score_threshold).flatten()
            selected = eligible[
                scores[batch, eligible].argsort(descending=True, stable=True)[: self.max_objects]
            ]
            count = len(selected)
            boxes[batch, :count] = candidates[batch, selected].clamp(0, 1)
            object_scores[batch, :count] = scores[batch, selected]
            valid[batch, :count] = True
        decoded = self.model.forward_masks(*core[:3], rp, boxes, core[5], core[7])
        masks = dict(
            zip(("object_mask_boxes", "object_masks", "robot_mask_boxes", "robot_masks"), decoded)
        )
        probabilities = {
            name: paste_masks(
                masks[f"{name}_masks"], masks[f"{name}_mask_boxes"], tuple(rgb.shape[-2:])
            )
            for name in ("object", "robot")
        }
        probabilities["object"] *= valid[..., None, None]
        result = {
            "object_boxes": boxes,
            "object_scores": object_scores,
            "object_valid": valid,
            "mask_probabilities": probabilities,
            "roi_masks": masks,
            "robot_prompt_available": torch.full(
                (len(rgb),), rp is not None, device=rgb.device, dtype=torch.bool
            ),
            "robot_score_kind": "roi_validity" if rp is not None else "detection_confidence",
        }
        result["robot_box"], result["robot_score"] = core[5:7]
        probabilities["robot"] *= (core[6] >= self.score_threshold)[:, None, None, None]
        result["robot"] = self.model.robot
        return result


class SharedPredictor(SegmentationPredictor):
    @torch.inference_mode()
    def __call__(self, left, right, *, robot_sphere=None, calibration=None):
        rgb, right = image_tensor(left, self.device), image_tensor(right, self.device)
        prior = sphere_prompt(robot_sphere, rgb)
        outputs = self.model(rgb, right, prior)
        result = self.decode(rgb, prior, outputs[1:])
        result["disparity"] = outputs[0]
        if calibration is not None:
            from .stereo_inference import calibrated_depth

            result.update(calibrated_depth(outputs[0], calibration, self.device))
        return result
