# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit read adapter for existing single-view and dual-pole tabletop HDF5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import instance_annotations


class LegacyTabletopDataset:
    """Read legacy image/robot/stereo records with one object category."""

    def __init__(self, root, *, split=None, rig=None, seed=42, robot_prompts=False):
        import h5py

        self.root = Path(root)
        self.records = []
        self.robot_prompts = robot_prompts
        scenes = []
        for path in sorted(self.root.glob("tabletop_*.h5")):
            with h5py.File(path, "r") as stream:
                count = int(stream.attrs["valid_frames"])
                rigs = list(stream["views"]) if "views" in stream else ["camera"]
                if rig is not None:
                    if rig not in rigs:
                        raise ValueError(f"Unknown legacy rig {rig}")
                    rigs = [rig]
                frame_ids = stream["frame_id"][:count]
                for row, scene_id in enumerate(frame_ids):
                    scenes.append(int(scene_id))
                    self.records.extend((path, row, camera, int(scene_id)) for camera in rigs)
        if not self.records:
            raise ValueError("No tabletop_*.h5 legacy shards found")
        ids = np.random.default_rng(seed).permutation(sorted(set(scenes))).tolist()
        n = max(1, len(ids) // 10) if len(ids) > 2 else 0
        splits = {
            "validation": set(ids[:n]),
            "test": set(ids[n : 2 * n]),
            "train": set(ids[2 * n :]),
        }
        if split is not None:
            self.records = [r for r in self.records if r[3] in splits[split]]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import h5py

        path, row, rig, scene_id = self.records[index]
        with h5py.File(path, "r") as stream:
            group = stream[f"views/{rig}"] if "views" in stream else stream
            names = (
                "rgb_left",
                "rgb_right",
                "disparity_left",
                "semantic_mask",
                "object_instance_mask",
                "robot_mask_left",
                "robot_sphere_mask_left",
            )
            result = {name: group[name][row] for name in names if name in group}
            if "rgb_right" in result:
                result["disparity_left"] = result["disparity_left"].astype(np.float32)
                result["disparity_valid"] = np.isfinite(result["disparity_left"]) & (
                    result["disparity_left"] > 0
                )
            categories = {}
            physical = {}
            if "instance_id" in group:
                count = len(group["instance_id"][row])
                for slot in range(count):
                    if "instance_valid" in group and not group["instance_valid"][row, slot]:
                        continue
                    local = int(group["instance_id"][row, slot])
                    legacy_category = int(group["category_id"][row, slot])
                    if legacy_category not in (1, 2):
                        raise ValueError(f"Unknown legacy category {legacy_category}")
                    categories[local] = 0
                    if "scene_instance_id" in group:
                        physical[local] = int(group["scene_instance_id"][row, slot])
            result["instances"] = instance_annotations(
                result["object_instance_mask"], physical, categories
            )
            result["task_supervision_valid"] = np.array(
                [
                    True,
                    "robot_mask_left" in result,
                    "disparity_left" in result,
                ],
                bool,
            )
            result["prompt_available"] = np.array(
                [
                    self.robot_prompts and "robot_sphere_mask_left" in result,
                ],
                bool,
            )
            metadata = stream["frame_metadata_json"][row]
            result.update(scene_id=scene_id, rig_id=rig, scene_metadata=json.loads(metadata))
            if "calibration" in stream:
                cameras = list(stream["views"])
                number = cameras.index(rig)
                result["calibration/K_left"] = stream["calibration/K"][row, number, 0]
                result["calibration/K_right"] = stream["calibration/K"][row, number, 1]
                result["calibration/baseline_m"] = stream["calibration/stereo_baseline_m"][
                    row, number
                ]
            return result
