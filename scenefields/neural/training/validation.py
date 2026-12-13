# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paired aligned and shifted sphere-prior validation contracts."""

PRIOR_SHIFT_RGB_OFFSETS = tuple(
    (dx, dy) for dy in (-6, 0, 6) for dx in (-6, 0, 6) if dx or dy
)


def summarize_prior_validation(rows):
    """Equal-head selection: half aligned-all-modes, half shifted-prior modes.

    Every prompted scene/mode must have aligned plus all eight translations.
    Image-only scenes appear once and are retained in the aligned score.
    Average dataset/mode cells within each head, then heads equally.
    """
    paired = {}
    for row in rows:
        key = (row['variant'], row['group'], row['mode'], row['scene_id'])
        offset = tuple(row['offset_rgb'])
        seen = paired.setdefault(key, set())
        if offset in seen:
            raise ValueError(f'Duplicate scene/offset: {key}, {offset}')
        seen.add(offset)
    for key, offsets in paired.items():
        expected = {(0, 0)}
        if key[2] != 'without_prior':
            expected.update(PRIOR_SHIFT_RGB_OFFSETS)
        if offsets != expected:
            raise ValueError(f'Incomplete paired shifts: {key}')

    def aggregate(records):
        cells = {}
        for row in records:
            cells.setdefault((row['variant'], row['group'], row['mode']), []).append(row)
        means = {}
        heads = {}
        for (head, group, mode), values in cells.items():
            entry = {'samples': len(values)}
            for metric in ('iou', 'precision', 'recall', 'full_iou', 'held_coverage', 'detector_recall50'):
                available = [x[metric] for x in values if x.get(metric) is not None]
                if available:
                    entry[metric] = sum(available) / len(available)
            means[group + '/' + mode] = entry
            heads.setdefault(head, []).append(entry['iou'])
        return {head: sum(values) / len(values) for head, values in heads.items()}, means

    aligned, cells = aggregate([r for r in rows if tuple(r['offset_rgb']) == (0, 0)])
    shifted, shifted_cells = aggregate([r for r in rows if tuple(r['offset_rgb']) != (0, 0)])
    if not aligned or aligned.keys() != shifted.keys():
        raise ValueError('Every head needs both aligned and shifted validation')
    heads = {head: (aligned[head] + shifted[head]) / 2 for head in aligned}
    return dict(score=sum(heads.values()) / len(heads),
                aligned_score=sum(aligned.values()) / len(aligned),
                shifted_score=sum(shifted.values()) / len(shifted),
                head_scores=heads, aligned_head_scores=aligned, shifted_head_scores=shifted,
                cells=cells, shifted_cells=shifted_cells,
                selection_contract='v2: 50% aligned all-mode IoU + 50% shifted provided-prior IoU; equal heads, then dataset/mode cells; eight fixed RGB offsets +/-6px')
