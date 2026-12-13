# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared HDF5 records to canonical model targets, without simulator imports."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from scenefields.data import Hdf5Dataset


class TrainingDataset:
    def __init__(
        self,
        root,
        *,
        split="train",
        rig=None,
        image_hw=(376, 672),
        max_instances=24,
        source_format="scenefields",
        robot_prompts=False,
        robot_prompt_mode="robot_only",
        robot_prompt_dropout=0.0,
        seed=42,
    ):
        if robot_prompt_mode not in {"robot_only", "robot_plus_held_object", "paired"}:
            raise ValueError("Unknown robot_prompt_mode")
        if not 0 <= robot_prompt_dropout <= 1:
            raise ValueError("robot_prompt_dropout must be finite in [0, 1]")
        conditional = robot_prompt_mode != "robot_only"
        if conditional and (not robot_prompts or source_format != "scenefields"):
            raise ValueError("Conditional modes require SceneFields data and robot_prompts=True")
        if source_format == "legacy_tabletop":
            from scenefields.legacy_data import LegacyTabletopDataset

            self.data = LegacyTabletopDataset(
                root,
                split=split,
                rig=rig,
                robot_prompts=robot_prompts,
                seed=seed,
            )
        elif source_format == "scenefields":
            self.data = Hdf5Dataset(root, split=split, rig=rig)
        else:
            raise ValueError("source_format must be scenefields or legacy_tabletop")
        self.hw = tuple(image_hw)
        if len(self.hw) != 2 or min(self.hw) < 2:
            raise ValueError("image_hw must contain height and width of at least two pixels")
        self.max_instances = max_instances
        self.robot_prompts = robot_prompts
        self.robot_prompt_dropout = robot_prompt_dropout
        self.conditional = conditional
        if conditional and "conditional_robot_prompts" not in self.data.manifest:
            raise ValueError("Dataset has no conditional_robot_prompts contract")
        kinds, inspected = set(), set()
        held_flags = {}
        self.samples = []
        import h5py

        for index, record in enumerate(self.data.records):
            key = (record[0], record[2])
            if key not in inspected:
                with h5py.File(record[0], "r") as stream:
                    group = stream[f"views/{record[2]}"] if "views" in stream else stream
                    kinds.add("rgb_right" in group)
                    if conditional:
                        from scenefields.sdg.conditional import CONDITIONAL_FIELDS

                        if not set(CONDITIONAL_FIELDS) <= group.keys():
                            raise ValueError("Dataset is missing conditional prompt fields")
                        held_flags[key] = group["held_object_present"][:]
                inspected.add(key)
            held = conditional and bool(held_flags[key][record[1]])
            if robot_prompt_mode == "paired":
                self.samples.append((index, False))
                if held:
                    self.samples.append((index, True))
            else:
                self.samples.append((index, held))
        if len(kinds) > 1:
            raise ValueError("Select a rig when combining mono and stereo training records")
        self.has_stereo = kinds == {True}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source_index, include_held = self.samples[index]
        record = self.data[source_index]
        if self.conditional:
            from scenefields.sdg.conditional import validate_conditional_prompts

            validate_conditional_prompts(record, required=True)
        _, source_w = record["rgb_left"].shape[:2]

        def resize(value, hw, mode="nearest"):
            value = torch.as_tensor(value.copy()).float()
            if value.ndim == 3:
                value = value.permute(2, 0, 1)
            else:
                value = value[None]
            kwargs = {"align_corners": False} if mode == "bilinear" else {}
            return F.interpolate(value[None], size=hw, mode=mode, **kwargs)[0]

        result = {
            "rgb": resize(record["rgb_left"], self.hw, "bilinear") / 255,
            "scene_id": record["scene_id"],
        }
        instance = resize(record["object_instance_mask"], self.hw)[0].long()
        areas = torch.zeros(self.max_instances, dtype=torch.long)
        boxes = torch.zeros(self.max_instances, 4)
        categories = torch.zeros(self.max_instances, dtype=torch.long)
        mapped = torch.zeros_like(instance)
        if len(record["instances"]) > self.max_instances:
            raise ValueError("Scene exceeds max_instances; increase training capacity")
        for slot, obj in enumerate(record["instances"]):
            active = instance == obj["instance_id"]
            mapped[active] = slot + 1
            areas[slot] = active.sum()
            if obj["category_id"] != 0:
                raise ValueError("Only object category 0 is supported")
            categories[slot] = 0
            ys, xs = torch.where(active)
            if len(xs):
                boxes[slot] = torch.tensor(
                    [
                        xs.min() / self.hw[1],
                        ys.min() / self.hw[0],
                        (xs.max() + 1) / self.hw[1],
                        (ys.max() + 1) / self.hw[0],
                    ]
                )
        result.update(instance=mapped, areas=areas, boxes=boxes, categories=categories)
        flags = record.get("task_supervision_valid", [True, True, "rgb_right" in record])
        robot = (
            (resize(record["robot_mask_left"], self.hw)[0] > 0).float()
            if "robot_mask_left" in record
            else torch.zeros(self.hw)
        )
        result["robot_detection"] = robot
        result["robot"] = robot.clone()
        result.update(
            object_supervision=torch.tensor(bool(flags[0])),
            robot_valid=torch.tensor(bool(flags[1])),
        )
        availability = record.get("prompt_available", [False])
        available = bool(availability[0]) and self.robot_prompts
        hw = tuple(x // 2 for x in self.hw)
        key = "robot_sphere_mask_left"
        target = robot
        if include_held:
            key = "robot_with_held_object_sphere_mask_left"
            target = (resize(record["robot_with_held_object_mask_left"], self.hw)[0] > 0).float()
            combined = resize(record[key], hw)[0] > 0
            base_prior = resize(record["robot_sphere_mask_left"], hw)[0] > 0
            if not torch.equal(target, robot) and torch.equal(combined, base_prior):
                raise ValueError("Conditional priors become identical at the training resolution")
        if available and self.robot_prompt_dropout:
            available = bool(torch.rand(()) >= self.robot_prompt_dropout)
        if available:
            if key not in record:
                raise ValueError(f"Available prompt is missing {key}")
            result["robot_prompt"] = (resize(record[key], hw)[0] > 0).float()
            result["robot"] = target.clone()
        else:
            result["robot_prompt"] = torch.ones(hw)
        result["robot_prompt_available"] = torch.tensor(available)
        result["robot_includes_held_object"] = torch.tensor(include_held and available)
        if "rgb_right" in record:
            result["right"] = resize(record["rgb_right"], self.hw, "bilinear") / 255
            valid = record.get("disparity_valid", record["disparity_left"] > 0)
            weight = resize(valid, self.hw, "bilinear")
            disparity = resize(record["disparity_left"] * valid, self.hw, "bilinear")
            result["disparity_valid"] = (weight > 0.999) & torch.isfinite(disparity)
            result["disparity_valid"] &= bool(flags[2])
            result["disparity"] = torch.where(
                result["disparity_valid"],
                disparity / weight.clamp_min(1e-8) * self.hw[1] / source_w,
                0,
            )
        return result
