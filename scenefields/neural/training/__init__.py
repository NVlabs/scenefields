# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Training utilities

This package provides dataset adapters, ROI-mask losses, prior augmentation,
and validation reductions for the [shared perception model](../../../API.md#perception).
Use these modules from your training loop; the package has no training CLI.

## Data and losses

```bash
python -m pip install -e '.[train]'
```

```python
from scenefields.neural.training.data import TrainingDataset

train = TrainingDataset(
    "data/tabletop", split="train", rig="front",
    image_hw=(720, 1280), robot_prompts=True,
)
sample = train[0]
```

`TrainingDataset` resizes images and targets, adjusts disparity in pixel units,
and returns object, robot, and available stereo supervision. Stored robot priors
require `robot_prompts=True`. Splits group physical scenes across camera views.
The `legacy_tabletop` source adapter supports externally stored tabletop shards.
See [dataset contracts](../../../API.md#scenes-and-datasets) for fields and storage.

For conditional held-object datasets, select `robot_prompt_mode="paired"` or
`"robot_plus_held_object"` with `robot_prompts=True`. Paired mode emits both
variants of held scenes and one robot-only sample of empty grippers, retaining
the physical scene's split. `sample["robot"]` is the selected segmentation
target; `sample["robot_detection"]` always contains the robot-only detector
target. Object instance targets stay unchanged. `robot_includes_held_object`
identifies the selected target, and `robot_prompt_available` marks the supplied
prior. Prior-derived crops use `sphere_boxes(sample["robot_prompt"][None])`,
matching `SharedModel`'s supplied-prior path.

`robot_prompt_dropout=0.2` drops whole priors with probability 0.2 using PyTorch's
worker RNG. A dropped sample uses the existing all-ones unavailable-prior sentinel,
clears both flags, and restores the robot-only segmentation target. Use the
availability flag to route image-only samples through your detector during
training; the image-only `SharedModel` inference call receives `robot_sphere=None`.
Keep dropout at zero for validation. The loader rejects paired targets whose
priors become identical after resizing to the requested training resolution.

`losses.mask_loss` supervises ROI masks. `prepare_mask_targets` and
`mask_loss_from_targets` separate target preparation from the optimization step
when compiling a training loop. Apply losses only where task supervision is
available. Center detector training loops consume heat, offset and size outputs
from `CenterDetector`; detection target generation and scheduling belong to the
training application.

## Prior augmentation and validation

`augmentation.jitter_sphere_prior` translates half-resolution priors by up to
three pixels per axis, equivalent to six image pixels. It selects half of
available priors by default, zero-fills borders, and retains the original if a
shift would empty it. Apply after prompt dropout and conditional target routing.
Shift the entire robot/held-object union; keep RGB and target masks fixed. Use
the perturbed prior for conditioning and sphere-derived crops.

`validation.summarize_prior_validation` requires paired aligned and eight fixed
six-image-pixel shifts for every prompted scene/mode. Image-only mode appears
once. It averages dataset/mode cells equally within each robot head, then heads
equally. The selection score weights aligned all-mode IoU and shifted
provided-prior IoU equally. Use this score for checkpoint selection and
validation-based learning-rate scheduling.
"""
