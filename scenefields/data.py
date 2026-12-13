# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulator-independent storage for synchronized scene and camera records."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT = "scenefields.dataset"
SCHEMA_VERSION = 3


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def instance_annotations(mask, physical_ids=None, categories=None):
    """Derive compact instance boxes/areas from the final visible mask."""
    mask = np.asarray(mask)
    ids = np.unique(mask)
    ids = ids[ids != 0]
    result = []
    for local_id in ids:
        ys, xs = np.nonzero(mask == local_id)
        result.append(
            {
                "instance_id": int(local_id),
                "scene_instance_id": int((physical_ids or {}).get(int(local_id), local_id)),
                "category_id": int((categories or {}).get(int(local_id), 0)),
                "bbox_xywh": [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() - xs.min() + 1),
                    int(ys.max() - ys.min() + 1),
                ],
                "area": len(xs),
            }
        )
    return result


class DatasetWriter:
    """Append synchronized scenes; readers only see atomically closed shards."""

    def __init__(self, root, manifest, *, shard_size=128, resume=False):
        import h5py

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "shards").mkdir(exist_ok=True)
        self.manifest = {**manifest, "format": FORMAT, "schema_version": SCHEMA_VERSION}
        self.shard_size = int(shard_size)
        if self.shard_size <= 0:
            raise ValueError("shard_size must be positive")
        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            if not resume or json.loads(manifest_path.read_text()) != self.manifest:
                raise ValueError(
                    "Existing dataset requires resume with identical configuration/assets"
                )
        else:
            atomic_json(manifest_path, self.manifest)
        self.count = 0
        self._file = None
        self._local = 0
        shards = sorted((self.root / "shards").glob("scenes_*.h5"))
        for path in shards:
            with h5py.File(path, "r") as stream:
                self.count += int(stream.attrs["valid_scenes"])
        self._shard_index = len(shards)
        partials = list((self.root / "shards").glob("*.partial"))
        if len(partials) > 1:
            raise ValueError("Multiple unfinished shards")
        if partials:
            if not resume:
                raise ValueError("Unfinished shard requires resume")
            self._file = h5py.File(partials[0], "r+")
            self._local = int(self._file.attrs["valid_scenes"])
            self.count += self._local

    def append(self, scene_id, views, metadata):
        import h5py

        if int(scene_id) != self.count:
            raise ValueError(f"Expected scene_id {self.count}, got {scene_id}")
        if set(views) != set(self.manifest["rigs"]):
            raise ValueError("Every scene must contain all configured camera rigs")
        arrays = {
            f"views/{rig}/{name}": np.asarray(value)
            for rig, view in views.items()
            for name, value in view.items()
            if name not in {"instances", "metadata"}
        }
        arrays["scenes/scene_id"] = np.asarray(scene_id, dtype=np.int64)
        if self._file is None:
            path = self.root / "shards" / f"scenes_{self._shard_index:06d}.h5.partial"
            self._file = h5py.File(path, "w")
            self._file.attrs.update(format=FORMAT, schema_version=SCHEMA_VERSION, valid_scenes=0)
        stream = self._file
        string_fields = {"scenes/metadata_json": json.dumps(metadata)}
        string_fields.update(
            {
                f"views/{rig}/instances_json": json.dumps(view.get("instances", []))
                for rig, view in views.items()
            }
        )
        for name, value in arrays.items():
            if name not in stream:
                if self._local:
                    raise ValueError(f"Field {name} appeared after the first scene")
                stream.create_dataset(
                    name,
                    (self.shard_size, *value.shape),
                    dtype=value.dtype,
                    chunks=(1, *value.shape) if value.ndim else None,
                )
            dataset = stream[name]
            if dataset.shape[1:] != value.shape or dataset.dtype != value.dtype:
                raise ValueError(f"Inconsistent shape/dtype for {name}")
            dataset[self._local] = value
        actual = set()
        stream.visititems(
            lambda name, value: (
                actual.add(name)
                if isinstance(value, h5py.Dataset) and value.dtype.kind != "O"
                else None
            )
        )
        if actual != set(arrays):
            raise ValueError("Scene fields differ from the shard schema")
        for name, value in string_fields.items():
            if name not in stream:
                stream.create_dataset(name, (self.shard_size,), dtype=h5py.string_dtype("utf-8"))
            stream[name][self._local] = value
        stream.flush()
        self._local += 1
        self.count += 1
        stream.attrs["valid_scenes"] = self._local
        stream.flush()
        if self._local == self.shard_size:
            self.close()

    def close(self):
        if self._file is not None:
            path = Path(self._file.filename)
            self._file.close()
            self._file = None
            path.replace(path.with_suffix(""))
            self._shard_index += 1
            self._local = 0


def write_split(root, *, seed=42, validation_fraction=0.1, test_fraction=0.1):
    import h5py

    root = Path(root)
    split = {"train": [], "validation": [], "test": []}
    ids = []
    for path in sorted((root / "shards").glob("*.h5")):
        with h5py.File(path, "r") as stream:
            ids.extend(int(x) for x in stream["scenes/scene_id"][: stream.attrs["valid_scenes"]])
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation/test fractions must be nonnegative and sum to less than one")
    ordered = np.random.default_rng(seed).permutation(sorted(ids)).tolist()
    nval = (
        max(1, int(len(ids) * validation_fraction)) if validation_fraction and len(ids) > 2 else 0
    )
    ntest = max(1, int(len(ids) * test_fraction)) if test_fraction and len(ids) > 2 else 0
    split["validation"] = ordered[:nval]
    split["test"] = ordered[nval : nval + ntest]
    split["train"] = ordered[nval + ntest :]
    atomic_json(root / "split.json", split)
    return split


class Hdf5Dataset:
    def __init__(self, root, *, split=None, rig=None):
        import h5py

        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if (self.manifest.get("format"), self.manifest.get("schema_version")) != (
            FORMAT,
            SCHEMA_VERSION,
        ):
            raise ValueError("Unsupported dataset format/schema")
        allowed = (
            None
            if split is None
            else set(json.loads((self.root / "split.json").read_text())[split])
        )
        rigs = [rig] if rig else list(self.manifest["rigs"])
        if not set(rigs) <= set(self.manifest["rigs"]):
            raise ValueError("Unknown camera rig")
        self.records = []
        for path in sorted((self.root / "shards").glob("*.h5")):
            with h5py.File(path, "r") as stream:
                for row, scene_id in enumerate(
                    stream["scenes/scene_id"][: stream.attrs["valid_scenes"]]
                ):
                    if allowed is None or int(scene_id) in allowed:
                        self.records.extend((path, row, camera) for camera in rigs)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import h5py

        path, row, rig = self.records[index]
        with h5py.File(path, "r") as stream:
            group = stream[f"views/{rig}"]
            result = {}
            group.visititems(
                lambda name, value: (
                    result.update({name: value[row]}) if isinstance(value, h5py.Dataset) else None
                )
            )
            result["instances"] = json.loads(result.pop("instances_json"))
            result["scene_id"] = int(stream["scenes/scene_id"][row])
            result["scene_metadata"] = json.loads(stream["scenes/metadata_json"][row])
            result["rig_id"] = rig
            return result
