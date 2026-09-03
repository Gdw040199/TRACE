# Sample handling adapted from data/latent_hoi.py and MotionGPT3's uploaded motion path.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Mapping

import numpy as np
import torch

from data.latent_hoi import HOIMotionDataset
from model.hoi_language.tasks import infer_object_category


@dataclass(frozen=True)
class DemoSample:
    motion: np.ndarray
    normalized_motion: np.ndarray
    length: int
    sequence_name: str
    collection: str
    object_points: np.ndarray
    obj_bps: np.ndarray | None
    caption: str | None
    source: str

    @property
    def object_category(self) -> str:
        return infer_object_category(self.sequence_name)


@dataclass(frozen=True)
class SampleRecord:
    index: int
    sequence_name: str
    collection: str
    length: int
    captions: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.sequence_name} | {self.length} frames"


class SampleCatalog:
    def __init__(
        self, data_root: str | Path, dataset: str, split: str, max_frames: int
    ) -> None:
        self.dataset = HOIMotionDataset(
            data_root=data_root,
            dataset=dataset,
            split=split,
            max_frames=max_frames,
            normalize=True,
            seed=0,
            random_crop=False,
            random_caption=False,
            load_obj_bps=True,
        )
        self.max_frames = int(max_frames)
        self.records = tuple(
            self._record(index, path) for index, path in enumerate(self.dataset.samples)
        )
        self._collection_by_sequence = {
            record.sequence_name: record.collection for record in self.records
        }

    @property
    def sample_choices(self) -> list[tuple[str, str]]:
        return [(record.label, str(record.index)) for record in self.records]

    @property
    def object_choices(self) -> list[tuple[str, str]]:
        choices: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for record in self.records:
            key = _object_key(record)
            if key in seen:
                continue
            seen.add(key)
            caption_count = len(self.generation_caption_choices(record.index))
            text_label = "text" if caption_count == 1 else "texts"
            choices.append(
                (
                    f"{key[1]} | {record.collection} | {caption_count} {text_label}",
                    str(record.index),
                )
            )
        return choices

    def generation_caption_choices(self, object_index: str | int) -> list[str]:
        selected = self.records[int(object_index)]
        key = _object_key(selected)
        captions: list[str] = []
        seen: set[str] = set()
        for record in self.records:
            if _object_key(record) != key:
                continue
            for caption in record.captions:
                if caption not in seen:
                    seen.add(caption)
                    captions.append(caption)
        if not captions:
            raise ValueError(
                f"No annotated generation text found for {key[1]} in {key[0]}"
            )
        return captions

    def load(self, index: str | int) -> DemoSample:
        item = self.dataset[int(index)]
        motion = _tensor_numpy(item, "motion_raw")
        normalized = _tensor_numpy(item, "motion")
        object_points = _tensor_numpy(item, "object_points")
        obj_bps_value = item.get("obj_bps")
        obj_bps = None if obj_bps_value is None else _as_numpy(obj_bps_value, "obj_bps")
        return DemoSample(
            motion=motion,
            normalized_motion=normalized,
            length=int(item["length"]),
            sequence_name=str(item["sequence_name"]),
            collection=str(item["collection"]),
            object_points=object_points,
            obj_bps=obj_bps,
            caption=str(item["caption"]) if item.get("caption") else None,
            source="dataset",
        )

    def load_upload(self, path: str | Path, max_mib: int) -> DemoSample:
        return load_project_archive(
            path,
            self.dataset.mean,
            self.dataset.std,
            self.max_frames,
            max_mib,
            self._collection_by_sequence,
            self.dataset.source_datasets,
            self.dataset.source_datasets[0]
            if len(self.dataset.source_datasets) == 1
            else None,
        )

    def _record(self, index: int, path: Path) -> SampleRecord:
        with np.load(path, allow_pickle=True) as archive:
            sequence_name = _archive_text(archive, "seq_name", path.parent.name)
            length = int(np.asarray(archive["length"]).item())
            captions = (
                _caption_options(archive["text"]) if "text" in archive.files else ()
            )
        return SampleRecord(
            index=index,
            sequence_name=sequence_name,
            collection=path.parents[2].name,
            length=min(length, self.max_frames),
            captions=captions,
        )


def load_project_archive(
    path: str | Path,
    mean: np.ndarray,
    std: np.ndarray,
    max_frames: int,
    max_mib: int,
    collection_by_sequence: Mapping[str, str] | None = None,
    known_collections: tuple[str, ...] = (),
    default_collection: str | None = None,
) -> DemoSample:
    source = Path(path)
    if source.suffix.lower() != ".npz":
        raise ValueError("HOI upload must be a .npz archive")
    if not source.is_file():
        raise FileNotFoundError(f"Uploaded HOI archive does not exist: {source}")
    if source.stat().st_size > int(max_mib) * 1024**2:
        raise ValueError(f"HOI archive exceeds the {max_mib} MiB upload limit")
    with np.load(source, allow_pickle=False) as archive:
        required = {"motion", "length", "seq_name", "obj_points"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"HOI archive is missing fields: {', '.join(missing)}")
        motion = np.asarray(archive["motion"], dtype=np.float32)
        length = int(np.asarray(archive["length"]).item())
        sequence_name = _archive_text(archive, "seq_name", "")
        collection = _archive_text(archive, "collection", "")
        object_points = np.asarray(archive["obj_points"], dtype=np.float32)
        obj_bps = (
            np.asarray(archive["obj_bps"], dtype=np.float32)
            if "obj_bps" in archive.files
            else None
        )
        caption = _optional_text(archive, "text")
    if motion.ndim != 2 or motion.shape[1] != 195:
        raise ValueError(f"motion must have shape [frames, 195], got {motion.shape}")
    if not sequence_name:
        raise ValueError("seq_name must contain a non-empty string")
    if (
        object_points.ndim != 2
        or object_points.shape[1] != 3
        or object_points.shape[0] < 1
    ):
        raise ValueError(
            f"obj_points must have shape [points, 3], got {object_points.shape}"
        )
    if length < 1 or length > motion.shape[0]:
        raise ValueError(f"length must be in [1, {motion.shape[0]}], got {length}")
    if not np.isfinite(motion).all() or not np.isfinite(object_points).all():
        raise ValueError("motion and obj_points must contain only finite values")
    if obj_bps is not None and (obj_bps.size < 1 or not np.isfinite(obj_bps).all()):
        raise ValueError("obj_bps must contain finite values")
    if not collection and collection_by_sequence is not None:
        collection = str(collection_by_sequence.get(sequence_name, ""))
    if not collection:
        prefix = sequence_name.split("_", 1)[0].lower()
        if prefix in {name.lower() for name in known_collections}:
            collection = prefix
    if not collection and default_collection:
        collection = default_collection
    if not collection:
        raise ValueError(
            "collection is required unless seq_name matches a configured dataset sample"
        )
    if re.fullmatch(r"[A-Za-z0-9_-]+", sequence_name) is None:
        raise ValueError(
            "seq_name may contain only letters, numbers, underscores, and hyphens"
        )
    if re.fullmatch(r"[A-Za-z0-9_-]+", collection) is None:
        raise ValueError(
            "collection may contain only letters, numbers, underscores, and hyphens"
        )
    length = min(length, int(max_frames))
    motion = np.ascontiguousarray(motion[:length])
    normalized = np.ascontiguousarray(
        (motion - mean.reshape(1, -1)) / np.maximum(std, 1e-6).reshape(1, -1)
    )
    return DemoSample(
        motion=motion,
        normalized_motion=normalized,
        length=length,
        sequence_name=sequence_name,
        collection=collection,
        object_points=np.ascontiguousarray(object_points),
        obj_bps=None if obj_bps is None else np.ascontiguousarray(obj_bps),
        caption=caption,
        source="upload",
    )


def export_project_archive(sample: DemoSample, path: str | Path, caption: str) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values: dict[str, object] = {
        "motion": sample.motion,
        "length": np.asarray(sample.length, dtype=np.int64),
        "seq_name": np.asarray(sample.sequence_name),
        "collection": np.asarray(sample.collection),
        "obj_points": sample.object_points,
        "text": np.asarray(caption),
    }
    if sample.obj_bps is not None:
        values["obj_bps"] = sample.obj_bps
    np.savez_compressed(output, **values)
    return output


def _archive_text(archive: np.lib.npyio.NpzFile, key: str, fallback: str) -> str:
    if key not in archive.files:
        return fallback
    value = np.asarray(archive[key])
    value = value.item() if value.ndim == 0 else value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value).strip()


def _optional_text(archive: np.lib.npyio.NpzFile, key: str) -> str | None:
    if key not in archive.files:
        return None
    try:
        text = _archive_text(archive, key, "")
    except ValueError:
        return None
    return text or None


def _caption_options(value: object) -> tuple[str, ...]:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _caption_options(value.item())
        captions: list[str] = []
        for item in value.reshape(-1):
            captions.extend(_caption_options(item))
        return tuple(captions)
    if isinstance(value, np.generic):
        return _caption_options(value.item())
    if isinstance(value, Mapping):
        return _caption_options(value.get("caption"))
    if isinstance(value, (list, tuple)):
        captions: list[str] = []
        for item in value:
            captions.extend(_caption_options(item))
        return tuple(captions)
    if isinstance(value, bytes):
        return _caption_options(value.decode("utf-8"))
    if isinstance(value, str):
        text = value.strip()
        return (text,) if text else ()
    return ()


def _object_key(record: SampleRecord) -> tuple[str, str]:
    return record.collection, infer_object_category(record.sequence_name)


def _tensor_numpy(item: Mapping[str, object], name: str) -> np.ndarray:
    value = item.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Dataset sample is missing tensor {name}")
    return value.detach().cpu().numpy().astype(np.float32, copy=False)


def _as_numpy(value: object, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(np.float32, copy=False)
    array = np.asarray(value, dtype=np.float32)
    if array.size < 1:
        raise ValueError(f"{name} cannot be empty")
    return array
