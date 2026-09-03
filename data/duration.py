from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from torch.utils.data import Dataset

from .latent_hoi import _archive_text, _captions, resolve_dataset_sources


@dataclass(frozen=True)
class DurationRecord:
    sequence_name: str
    collection: str
    captions: tuple[str, ...]
    length: int
    archive_path: Path


def discover_duration_records(
    data_root: str | Path,
    dataset: str,
    split: str,
    max_frames: int = 300,
) -> list[DurationRecord]:
    if split not in {"train", "test"}:
        raise ValueError("Duration data split must be train or test")
    root = Path(data_root)
    split_name = "test_seq.txt" if split == "train" else "test_seq_orig.txt"
    split_path = root / "stats" / split_name
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing split definition: {split_path}")
    held_out = {
        line.strip() for line in split_path.read_text().splitlines() if line.strip()
    }
    records: list[DurationRecord] = []
    for collection in resolve_dataset_sources(dataset):
        sequence_root = root / collection / "sequences_canonical"
        if not sequence_root.is_dir():
            raise FileNotFoundError(f"Missing duration data directory: {sequence_root}")
        for sequence_path in sorted(sequence_root.iterdir()):
            archive_path = sequence_path / "data.npz"
            is_held_out = sequence_path.name in held_out
            include = not is_held_out if split == "train" else is_held_out
            if not include or not archive_path.is_file():
                continue
            with np.load(archive_path, allow_pickle=True) as archive:
                sequence_name = _archive_text(
                    archive, "seq_name", sequence_path.name
                )
                captions = _captions(archive["text"]) if "text" in archive else ()
                raw_length = int(np.asarray(archive["length"]).item())
                motion_frames = (
                    int(archive["motion"].shape[0])
                    if "motion" in archive
                    else raw_length
                )
            captions = tuple(dict.fromkeys(text.strip() for text in captions if text.strip()))
            if not captions:
                continue
            length = min(raw_length, motion_frames, int(max_frames))
            if length < 1:
                continue
            records.append(
                DurationRecord(
                    sequence_name=sequence_name,
                    collection=collection,
                    captions=captions,
                    length=length,
                    archive_path=archive_path,
                )
            )
    if not records:
        raise FileNotFoundError(
            f"No captioned duration records found for dataset={dataset} split={split}"
        )
    return records


def split_duration_records(
    records: Sequence[DurationRecord],
    validation_fraction: float,
    seed: int,
) -> tuple[list[DurationRecord], list[DurationRecord]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if len(records) < 2:
        raise ValueError("At least two duration records are required")
    groups: dict[tuple[str, int], list[DurationRecord]] = defaultdict(list)
    for record in records:
        groups[(record.collection, (record.length - 1) // 40)].append(record)
    target = max(1, min(len(records) - 1, round(len(records) * validation_fraction)))
    quotas: dict[tuple[str, int], int] = {}
    remainders: list[tuple[float, tuple[str, int]]] = []
    assigned = 0
    for key, group in groups.items():
        desired = len(group) * validation_fraction
        quota = min(len(group), math.floor(desired))
        quotas[key] = quota
        assigned += quota
        remainders.append((desired - quota, key))
    for _, key in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if assigned >= target:
            break
        if quotas[key] < len(groups[key]):
            quotas[key] += 1
            assigned += 1
    validation_keys: set[tuple[str, str]] = set()
    for key, group in groups.items():
        ranked = sorted(
            group,
            key=lambda record: _stable_rank(seed, record.collection, record.sequence_name),
        )
        validation_keys.update(
            (record.collection, record.sequence_name)
            for record in ranked[: quotas[key]]
        )
    train = [
        record
        for record in records
        if (record.collection, record.sequence_name) not in validation_keys
    ]
    validation = [
        record
        for record in records
        if (record.collection, record.sequence_name) in validation_keys
    ]
    if not train or not validation:
        raise RuntimeError("Duration split produced an empty partition")
    return train, validation


class DurationCaptionDataset(Dataset[dict[str, object]]):
    def __init__(
        self,
        records: Sequence[DurationRecord],
        unit_length: int,
        max_frames: int,
        random_caption: bool,
        seed: int,
    ) -> None:
        self.records = tuple(records)
        self.unit_length = int(unit_length)
        self.max_frames = int(max_frames)
        self.random_caption = bool(random_caption)
        self.seed = int(seed)
        self.epoch = 0
        if not self.records:
            raise ValueError("DurationCaptionDataset requires records")

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        caption_index = 0
        if self.random_caption and len(record.captions) > 1:
            caption_index = _stable_rank(
                self.seed + self.epoch, record.collection, record.sequence_name
            ) % len(record.captions)
        return {
            "caption": record.captions[caption_index],
            "length": record.length,
            "sequence_name": record.sequence_name,
            "collection": record.collection,
        }


def collate_duration(batch: list[dict[str, object]]) -> dict[str, object]:
    import torch

    return {
        "captions": [str(item["caption"]) for item in batch],
        "lengths": torch.tensor([int(item["length"]) for item in batch]),
        "sequence_names": [str(item["sequence_name"]) for item in batch],
        "collections": [str(item["collection"]) for item in batch],
    }


def _stable_rank(seed: int, collection: str, sequence_name: str) -> int:
    payload = f"{int(seed)}:{collection}:{sequence_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
