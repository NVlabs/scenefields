# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Synthetic data generation

`scenefields.sdg` prepares object placements and robot states, renders in Isaac
Sim, and writes labeled RGB/stereo datasets for training and inference.
Robot scenes require cuRobo for FK, IK, collision checks, and spheres.
Use `robot: null` for robot-free clutter; mesh placement still uses FCL checks.

[Scene and dataset APIs](../../API.md#scenes-and-datasets) ·
[Training utilities](../neural/training/__init__.py)

## Installation

Run commands from the repository root. In the robot-preparation environment,
install cuRobo with `curobo.inverse_kinematics.InverseKinematics`, then SceneFields:

```bash
python -m pip install -e /path/to/curobo
python -m pip install -e '.[sdg]'
python -c 'from curobo.inverse_kinematics import InverseKinematics'
```

The renderer requires Isaac Sim >=6.1,<7 and Python 3.12. Example setup for 6.2:

```bash
python3.12 -m venv /path/to/isaac6-env
source /path/to/isaac6-env/bin/activate
python -m pip install --upgrade pip
python -m pip install 'isaacsim[all,extscache]==6.2.0.0' --extra-index-url https://pypi.nvidia.com
python -m pip install numpy PyYAML h5py scipy Pillow
python -m pip install --no-deps -e /path/to/scenefields
```

Set the selected interpreters in your scene YAML:

```yaml
environments:
  robot_python: /path/to/curobo-env/bin/python
  isaac_python: /path/to/isaac6-env/bin/python
  # grasp_python: /path/to/grasp-env/bin/python
```

Each defaults to the executable launching generation. Install SceneFields in
every selected environment. Generation's parent process needs NumPy, YAML,
HDF5, and SciPy; the SDG extra supplies them.

For unattended rendering, accept the NVIDIA Omniverse license and set
`OMNI_KIT_ACCEPT_EULA=YES` in the generation process's environment. Otherwise
Isaac prompts on stdin before starting the renderer.

## Generate a dataset

```bash
cp configs/tabletop.yaml configs/my_scene.yaml
# Edit the scene, environment paths, and output directory.
scenefields generate --config configs/my_scene.yaml
scenefields validate --dataset data/tabletop
```

The starter scene generates eight arrangements with a toy robot, two to four
procedural objects, a table, and one stereo rig named `front`. Its output is
`data/tabletop`. Completed output directories are not overwritten.

| Configuration | Settings |
| --- | --- |
| `robot` | URDF, cuRobo config, base pose, end-effector link, package roots |
| `objects` | Count, local meshes or procedural families, units, size range |
| `environment` | Table, placement region, fixed boxes or meshes |
| `cameras` | Rig ID, mono/stereo kind, resolution, intrinsics, optical pose, baseline, jitter |
| `acceptance` | Visibility requirements and attempt limits |
| `output`, `num_scenes`, `shard_size`, `seed` | Destination, size, storage, sampling |

Paths resolve relative to the YAML file. Imported meshes use `units` for metric
conversion and optional `longest_axis_m` for sampled scaling. Detection category
is object=0. Procedural families include `box`, `mug`, `bowl`, `glass`, `plate`,
`lever_switch`, `knob`, `handle`, and `handwheel`.

URDF geometry and the cuRobo config must describe the same robot. The config
supplies collision spheres. Revolute, continuous, prismatic, fixed, and mimic
joints are supported; floating/planar joints require a fixed-base representation.

Camera optical axes are x right, y down, z forward. Stereo eyes share intrinsics
and rigid jitter; the right eye lies along optical x at `baseline_m`.
See the [scene API](../../API.md#scenes-and-datasets) and
[example configuration](../../configs/tabletop.yaml) for scene inputs.

## Camera and appearance randomization

`camera_samples_per_scene` captures multiple camera views of one arrangement:

```yaml
num_scenes: 1000
camera_samples_per_scene: 10
rt_subframes: 4
```

One configured camera produces 10,000 labeled records. Samples are named
`CAMERA__sample_000`, `CAMERA__sample_001`, and so on in HDF5. All views of one
physical scene share a split. Camera jitter and visibility rejection apply to
each capture; `kind: mono` and `kind: stereo` are supported.

Appearance controls include randomized materials/lighting, local object/table
texture pools, HDRIs, dome intensity, and fill lighting. Textured objects need
UVs. `table_textures` takes precedence over `table_texture`. Supplied HDRIs and
textures are recorded in metadata and hashed for resume; no HDRIs are bundled.
Placement is static and collision-checked, without gravity settling or stacking.
Collision checks include surface intersections and containment in closed mesh
material, preserving empty cavities and openings.

`appearance.robot_link_colors` independently samples named RGB colors for selected
URDF links once per physical scene. Bindings override imported materials on those
links, and selected names/RGB values are recorded in scene appearance metadata:

```yaml
appearance:
  robot_link_colors:
    wrist_camera_mount:
      black: [0.018, 0.018, 0.018]
      dark_grey: [0.075, 0.075, 0.075]
      dark_blue: [0.018, 0.035, 0.085]
```

The camera itself uses fixed silver housing and a black front panel, matching
the [Gemini 305 appearance](https://store.orbbec.com/products/gemini-305).
Do not include `wrist_camera` in `robot_link_colors`: a link-wide override would
erase its housing/front material separation. Only the mount changes color.

To assemble a supplied linear-4310 YAM with the pinned upstream wrist body and
mount, run from the repository root in the CUDA/cuRobo SDG environment:

```bash
python examples/reference/assemble_yam_wrist_camera.py \
  --urdf /external/path/yam_single.urdf \
  --robot-config /external/path/robot.yml \
  --output /external/path/yam_camera
```

The supplied URDF must have a neighboring prepared-model `manifest.json` whose
hashes match the URDF and all referenced meshes. Prepare it through
`curobo_deploy`'s pinned `robot_controllers/yam_controller/tools/download_assets.py`
recipe. When matching its printable finger kit, use the CAD revision named in
`hardware/fingertips/manifest.json` and its assembled meshes in metres; individual
print-bed STLs cannot be substituted directly. An older generated `robot_assets`
directory is not the source authority.

The output retains source hashes, upstream
license, frame alignment, and sphere-fit metrics; production URDFs and meshes
are external inputs and are not bundled with SceneFields.
The upstream asset is named `d405_wrist_linear_4310.stl`; the visual partition
approximates Gemini 305 appearance on that mesh, rather than substituting official
Gemini CAD. Collision geometry and sphere fits are unaffected by the partition.

## Tabletop grasp scenes

| `interaction.mode` | Preparation |
| --- | --- |
| `tabletop_clutter` | Place objects and sample a collision-free robot state |
| `tabletop_grasp` | Generate grasp candidates and solve cuRobo IK |

Grasp scenes require `.[grasp]`, matching GraspGenX artifacts and gripper
embeddings, a rigid tool transform, closure joint, and two pad links. Closure
checks bilateral opposing contact and nonpenetration; changed joints must be
active in cuRobo and target meshes must contain closed solid components.
The toy arm has no gripper; supply a compatible robot/gripper configuration.
Geometric feasibility does not establish physical grasp success.

## Storage, validation, and resume

Generation prepares assets and poses, renders, groups splits by physical scene,
validates labels, writes a file-size inventory, and atomically promotes the dataset:

```text
data/tabletop/
  manifest.json
  split.json
  shards/scenes_000000.h5
  rejections.jsonl
  validation.json
  files.json
  generation_complete.json
```

The default preparation cache is `data/tabletop.cache`; interrupted output stays
in `data/tabletop.staging`. To prepare separately or resume:

```bash
scenefields prepare --config configs/my_scene.yaml --cache /path/to/cache
scenefields generate --config configs/my_scene.yaml --resume
```

Resume requires identical configuration text and unchanged file sizes and
modification/change timestamps for source resources and the pose catalog.
These metadata checks detect ordinary local edits, without guaranteeing content
identity. Complete scenes are retained and partial rows rewritten.
`--robot-python` overrides the preparation interpreter; `--cache` selects the
cache directory. Preparation caches use `scenefields.sdg-preparation-v2`.

Scene splits use a seeded permutation of sorted physical scene IDs. Keep
`split.json` with the dataset to reuse its exact training, validation, and test
membership. Procedural mesh caches match the complete generation recipe,
including the generator version, and assign numeric IDs to new entries.

Datasets use `scenefields.dataset` schema 3 with object/robot/stereo supervision
and a separate optional robot prior. Validation checks visible masks and boxes,
metric depth, stereo calibration/disparity, ownership, and split isolation.
Empty scenes bypass minimum object counts; `minimum_robot_pixels_one_view`
controls robot visibility. Use zero validation/test split fractions only for
training additions with an independently retained holdout.

The robot-only mask and nonzero object instances must match semantic IDs 1 and 2,
respectively. Class and instance masks use integers; robot and sphere masks use
binary integer or boolean arrays. Depth/disparity validity and availability
flags are boolean. Pixel fields must share their view's height and width.

Mesh conversion completes before capture. Persistent labeled slots and ownership
checks prevent accepting depth pixels without valid geometry labels. Repeated
annotation failures save evidence in the cache's `annotation_failures` directory
and trigger bounded worker restarts from the first uncommitted scene. Other
worker errors fail immediately. Inspect `pose_rejections.jsonl` for preparation
failures and dataset `rejections.jsonl` for visibility failures.

### Conditional robot and held-object supervision

For datasets with prepared, contact-checked held poses, set
`robot.conditional_held_object_prompts: true` and keep `sphere_prompts: true`.
Preparation fits up to `robot.held_object_sphere_count` spheres (default 32) to
the identified target mesh using cuRobo's deterministic voxel fit, cached per
metric asset. Thin-shell convex-hull use is recorded in `held_object_sphere_fit`;
failed voxel fits stop preparation. The final grasp's object scale and world pose
produce `held_object_spheres_world` as `[x, y, z, radius]` values. Empty-gripper
records have no interaction and no object spheres. Existing pose caches without
these fields require fresh preparation. The renderer preserves separate object
instances and adds:

| Prompt variant | Prior field | Robot/removal target field |
| --- | --- | --- |
| Robot only | `robot_sphere_mask_left` | `robot_mask_left` |
| Robot plus held object | `robot_with_held_object_sphere_mask_left` | `robot_with_held_object_mask_left` |

`held_object_mask_left`, `held_object_sphere_mask_left` and
`held_object_present` are also retained. Both variants use the same RGB and
physical scene ID, so they cannot leak across train/validation splits. Object
head targets remain `object_instance_mask` in both cases. Whole-prior dropout
must revert the robot target to robot-only; robot detection supervision also
remains robot-only. With a supplied prior, mask crops should follow the supplied
sphere union, as in the fixed-prior deployment engine.

`acceptance.minimum_held_object_pixels` defaults to 1 for conditional scenes.
`minimum_added_object_sphere_pixels` and
`minimum_added_object_sphere_pixels_half` require distinguishable paired inputs
at full and network-prior resolution. The validator rejects contradictory
paired labels when the object spheres add no input information. A single binary
prior cannot signal the presence of extra spheres if their projection is
entirely contained in the robot-only prior.

Use `TrainingDataset(..., robot_prompts=True, robot_prompt_mode="paired")`
to emit both variants for held scenes and one robot-only sample for empty
grippers. `"robot_plus_held_object"` selects only combined samples; the default
`"robot_only"` preserves standard training. The loader checks distinguishability
again at the requested training resolution. Set `robot_prompt_dropout` to a
probability in `[0, 1]` during training; leave it at zero for validation. See the
[training utilities](../neural/training/__init__.py) for target and crop routing.

### Cameras around the full workspace

A camera's optional `random_view` samples an optical pose around a target,
instead of perturbing its configured calibration:

```yaml
random_view:
  radius_m: [0.45, 1.8]
  azimuth_deg: [-180, 180]
  elevation_deg: [5, 85]
  roll_deg: [-180, 180]
  target_xyz_m: [0.1, 0, 0.35]
  target_jitter_xyz_m: [0.2, 0.2, 0.2]
```

Azimuth covers every side; elevation is uniform in solid angle. Radius, target
jitter and roll are sampled independently. Visibility rejection preserves the
requested proposal ranges, and the actual accepted optical transform is saved
in every view's calibration. Resolution and intrinsics remain configured
explicitly; set `resolution_hw: [720, 1280]` for 720p output.
"""

PREPARATION_FORMAT = "scenefields.sdg-preparation-v2"


def generate(config, **kwargs):
    from .generate import generate as run

    return run(config, **kwargs)


__all__ = ["generate"]
