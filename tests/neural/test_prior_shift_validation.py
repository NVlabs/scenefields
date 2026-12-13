# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robustness selection must measure every paired shift without scene weighting bias."""
import pytest

from scenefields.neural.training.validation import (
    PRIOR_SHIFT_RGB_OFFSETS,
    summarize_prior_validation,
)


def records(head, scene, aligned, shifted, image_only):
    base = dict(variant=head, group=head, scene_id=scene)
    result = [dict(**base, mode='robot_only', offset_rgb=offset, iou=aligned if offset == (0, 0) else shifted)
              for offset in [(0, 0), *PRIOR_SHIFT_RGB_OFFSETS]]
    result.append(dict(**base, mode='without_prior', offset_rgb=(0, 0), iou=image_only))
    return result


def test_selection_balances_conditions_and_heads_despite_unequal_scene_counts():
    rows = records('a', 1, 1., .5, .5)
    rows += records('b', 2, .8, .6, .4) + records('b', 3, .8, .6, .4)
    value = summarize_prior_validation(rows)
    assert value['aligned_score'] == pytest.approx((.75 + .6) / 2)
    assert value['shifted_score'] == pytest.approx((.5 + .6) / 2)
    assert value['score'] == pytest.approx((value['aligned_score'] + value['shifted_score']) / 2)


def test_missing_and_duplicate_translations_cannot_silently_bias_metric():
    rows = records('a', 1, .8, .7, .5)
    with pytest.raises(ValueError, match='Incomplete'):
        summarize_prior_validation(rows[1:])
    with pytest.raises(ValueError, match='Duplicate'):
        summarize_prior_validation(rows + [rows[0]])


def test_improved_alignment_cannot_hide_shifted_regression_in_reporting():
    old = summarize_prior_validation(records('a', 1, .9, .8, .6))
    new = summarize_prior_validation(records('a', 1, 1., .4, .6))
    assert new['aligned_score'] > old['aligned_score']
    assert new['shifted_score'] < old['shifted_score']
    assert new['score'] < old['score']
