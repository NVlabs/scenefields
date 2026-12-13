# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rejected grasp candidates must not move the next candidate's target."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scenefields.scene import pose_matrix
from scenefields.sdg.contact import ContactRejected
from scenefields.sdg.grasps import prepare_interaction
from scenefields.sdg.placement import PlacementRejected


@pytest.mark.parametrize("rejection", ["contact", "collision", "all"])
def test_grasp_retries_keep_original_target_pose(monkeypatch, rejection):
    config = {
        "robot": {"end_effector_link": "tool", "base_pose": {"xyz": [0.1, -0.2, 0.3]}},
        "interaction": {"mode": "tabletop_grasp", "T_grasp_from_tool": {"xyz": [0, 0, 0.01]}},
    }
    original = pose_matrix({"xyz": [0.4, 0.1, 0.5]})
    objects = [{"scene_instance_id": 3, "scale": 1.0, "T_world_from_object": original.tolist()}]
    candidates = np.stack([pose_matrix({"xyz": [0.02, 0, 0]}), np.eye(4)])
    goals, contacts = [], []
    base = pose_matrix(config["robot"]["base_pose"])
    expected_object = np.linalg.inv(base) @ original
    grasp_to_tool = pose_matrix(config["interaction"]["T_grasp_from_tool"])

    class Geometry:
        joint_names = ["opening"]

        def solve(self, goal):
            goals.append(goal[0].copy())
            # Rejected candidates must not change the shared physical object.
            np.testing.assert_array_equal(objects[0]["T_world_from_object"], original)
            return SimpleNamespace(
                success=torch.tensor([True]),
                js_solution=SimpleNamespace(position=torch.zeros(1, 1)),
            )

        def tool_transform(self, q):
            actual = goals[-1].copy()
            actual[:3, 3] += [0.001, -0.002, 0.003]  # A controlled nonzero FK residual.
            return actual[None]

        def full_joints(self, q):
            return {"opening": 0.05}

        def valid_joints(self, q):
            return [rejection != "collision" or len(goals) > 1]

    class Contact:
        def close(self, joints, mesh, transform):
            contacts.append(transform.copy())
            if rejection == "all" or (rejection == "contact" and len(contacts) == 1):
                raise ContactRejected("Controlled rejected candidate")
            return {"opening": 0.03}, {"pad_distances_m": [0.0002, 0.0002]}

    generator = SimpleNamespace(
        provenance={}, infer=lambda *args: (candidates.copy(), np.array([1.0, 0.5]))
    )
    monkeypatch.setattr("scenefields.sdg.grasps.asset_mesh", lambda *args: object())
    args = (config, objects, Geometry(), generator, np.random.default_rng(0), 0, Contact())
    if rejection == "all":
        with pytest.raises(PlacementRejected):
            prepare_interaction(*args)
        np.testing.assert_array_equal(objects[0]["T_world_from_object"], original)
    else:
        joints, interaction = prepare_interaction(*args)
        assert interaction["grasp_index"] == 1 and joints[0] == pytest.approx(0.03)
        # Only the successful candidate's FK-adjusted object pose is committed.
        np.testing.assert_allclose(objects[0]["T_world_from_object"], base @ contacts[-1])
    assert len(goals) == 2
    for goal, candidate, contact in zip(goals, candidates, contacts, strict=True):
        np.testing.assert_allclose(goal, expected_object @ candidate @ grasp_to_tool)
        np.testing.assert_allclose(contact[:3, 3], expected_object[:3, 3] + [0.001, -0.002, 0.003])
