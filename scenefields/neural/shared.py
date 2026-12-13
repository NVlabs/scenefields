# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-backbone stereo with private CenterNet detectors and mask projections."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from scenefields.perception import MODEL_NAME

from .backbone import SegmentationP2
from .centernet import CenterDetector, decode_centers
from .feature_adapters import RGBMatchedFeatureAdapters
from .prompts import sphere_boxes
from .seg import SegmentationHeads
from .stereo import StereoModel


class SharedModel(SegmentationHeads):
    architecture = MODEL_NAME
    detection_method = "centernet"

    def __init__(self, robot, config=None):
        super().__init__(robot, config)
        self.stereo = StereoModel(stable_fp16=True)
        self.adapters = RGBMatchedFeatureAdapters()
        self.p2 = SegmentationP2()
        self.object_detector = CenterDetector(self.config)
        self.robot_detector = CenterDetector(self.config)

    def _inputs(self, left, right=None):
        if left.ndim != 4 or left.shape[1] != 3 or min(left.shape[-2:]) < 64:
            raise ValueError("Expected Bx3xHxW RGB, at least 64x64")
        if right is not None and right.shape != left.shape:
            raise ValueError("Left and right RGB shapes must match")
        hw = tuple(left.shape[-2:])
        self.stereo.set_inference_shape(*hw)
        self.config = replace(self.config, input_hw=hw)
        for head in (self.objects, self.robot_head):
            head.config = head.mask_decoder.config = self.config
        padding = (0, max(192, (hw[1] + 15) // 16 * 16) - hw[1], 0, (-hw[0]) % 16)
        return F.pad(left, padding, mode="replicate"), hw, padding

    def _segment_dense(self, features, padded_rgb, prior, hw):
        if prior is not None and tuple(prior.shape) != (
            padded_rgb.shape[0],
            hw[0] // 2,
            hw[1] // 2,
        ):
            raise ValueError("Robot sphere prior must be Bx(H//2)x(W//2)")
        adapted = self.adapters(features, padded_rgb)
        p2 = self.p2(adapted)[..., : hw[0] // 2, : hw[1] // 2]
        pyramid = tuple(
            value[..., : (hw[0] + stride - 1) // stride, : (hw[1] + stride - 1) // stride]
            for value, stride in zip(adapted[1:], (4, 8, 16), strict=True)
        )
        quality, boxes = decode_centers(*self.object_detector(pyramid), hw)
        object_p4 = self.objects.image_adapters["p4"](pyramid[0])
        robot_p4 = self.robot_head.image_adapters["p4"](pyramid[0])
        if prior is not None:
            robot_box, robot_score = sphere_boxes(prior)
            auxiliary = ()
        else:
            robot_quality, robot_boxes = decode_centers(*self.robot_detector(pyramid), hw)
            auxiliary = (robot_quality, robot_boxes)
            index = robot_quality[..., 0].argmax(1)
            batch = torch.arange(len(index), device=index.device)
            robot_box = robot_boxes[batch, index][:, None]
            robot_score = robot_quality[batch, index, 0].sigmoid()
        return (
            p2,
            object_p4,
            robot_p4,
            quality,
            boxes,
            robot_box,
            robot_score,
            pyramid[1],
        ), auxiliary

    def _forward_joint(self, left_rgb, right_rgb, robot_sphere):
        left, hw, padding = self._inputs(left_rgb, right_rgb)
        right = F.pad(right_rgb, padding, mode="replicate")
        batch = left.shape[0]
        features = self.stereo.backbone(torch.cat((left, right)))
        lf, rf = tuple(x[:batch] for x in features), tuple(x[batch:] for x in features)
        initial, lp4, rp4, volume = self.stereo.stereo(lf[1:], rf[1:])
        _, disparity = self.stereo.refiner(left, lp4, rp4, volume, initial / 4.0)
        core, auxiliary = self._segment_dense(lf, left, robot_sphere, hw)
        return (disparity[..., : hw[0], : hw[1]], *core), auxiliary

    def forward_export(self, left_rgb, right_rgb, robot_sphere=None):
        """Expose dense robot decode boundaries for a checked ONNX graph fusion."""
        core, auxiliary = self._forward_joint(left_rgb, right_rgb, robot_sphere)
        return *core, *auxiliary

    def forward_core(self, rgb, robot_sphere=None):
        left, hw, _ = self._inputs(rgb)
        return self._segment_dense(self.stereo.backbone(left), left, robot_sphere, hw)[0]

    def forward_stereo(self, left, right):
        return self.stereo(left, right)

    def forward(self, left_rgb, right_rgb, robot_sphere=None):
        return self._forward_joint(left_rgb, right_rgb, robot_sphere)[0]
