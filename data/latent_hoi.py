# Adapted from LIGHT's data_loaders/humanml/data/dataset.py Text2MotionDatasetV3.
from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from pathlib import Path
import re
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


DATASET_GROUPS = {
    "interact": ("behave", "neuraldome", "chairs", "omomo", "imhd", "grab"),
}
SUPPORTED_DATASETS = ("omomo", "behave", "grab", "interact")


class _RepeatBatchSampler:
    def __init__(self, batch_sampler: Iterable[object]) -> None:
        self.batch_sampler = batch_sampler

    def __iter__(self) -> Iterator[object]:
        while True:
            yield from self.batch_sampler


class ContinuousDataLoader(DataLoader):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._epoch_batches = super().__len__()
        object.__setattr__(
            self, "batch_sampler", _RepeatBatchSampler(self.batch_sampler)
        )
        self._continuous_iterator = super().__iter__()

    def __len__(self) -> int:
        return self._epoch_batches

    def __iter__(self) -> Iterator[object]:
        for _ in range(self._epoch_batches):
            yield next(self._continuous_iterator)


class ObjectPairedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        categories: Iterable[str],
        batch_size: int,
        drop_last: bool,
        seed: int,
    ) -> None:
        self.categories = tuple(str(category) for category in categories)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size < 2 or self.batch_size % 2:
            raise ValueError(
                "Object-paired batches require an even batch_size of at least two"
            )
        if not self.categories:
            raise ValueError("Object-paired batches require at least one sample")
        groups: dict[str, list[int]] = {}
        for index, category in enumerate(self.categories):
            groups.setdefault(category, []).append(index)
        self.groups = tuple(tuple(indices) for indices in groups.values())
        paired_samples = sum(
            len(group) if len(group) % 2 == 0 else len(group) + 1
            for group in self.groups
            if len(group) >= 2
        )
        singleton_samples = sum(len(group) == 1 for group in self.groups)
        self.sample_count = paired_samples + singleton_samples

    def __len__(self) -> int:
        if self.drop_last:
            return self.sample_count // self.batch_size
        return (self.sample_count + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        pairs: list[tuple[int, int]] = []
        singletons: list[int] = []
        for source in self.groups:
            group = list(source)
            rng.shuffle(group)
            if len(group) == 1:
                singletons.extend(group)
                continue
            if len(group) % 2:
                group.append(group[0])
            pairs.extend(
                (group[index], group[index + 1]) for index in range(0, len(group), 2)
            )
        rng.shuffle(pairs)
        rng.shuffle(singletons)
        indices = [index for pair in pairs for index in pair] + singletons
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start : start + self.batch_size]
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch


def resolve_dataset_sources(dataset: str) -> tuple[str, ...]:
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset}. Choose from {SUPPORTED_DATASETS}"
        )
    return DATASET_GROUPS.get(dataset, (dataset,))


def infer_object_category(sequence_name: str) -> str:
    category = sequence_name.rsplit("_", 1)[-1].replace("-", " ").strip()
    category = re.sub(r"\d+$", "", category).replace("_", " ").strip()
    return category or "object"


def _archive_text(archive: np.lib.npyio.NpzFile, key: str, fallback: str) -> str:
    if key not in archive.files:
        return fallback
    value = np.asarray(archive[key])
    value = value.item() if value.ndim == 0 else value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _captions(value: object) -> tuple[str, ...]:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _captions(value.item())
        if value.size == 0:
            return ()
        captions: list[str] = []
        for item in value.reshape(-1):
            captions.extend(_captions(item))
        return tuple(captions)
    if isinstance(value, np.generic):
        return _captions(value.item())
    if isinstance(value, dict):
        caption = value.get("caption")
        return () if caption is None else _captions(caption)
    if isinstance(value, (list, tuple)):
        captions: list[str] = []
        for item in value:
            captions.extend(_captions(item))
        return tuple(captions)
    if isinstance(value, bytes):
        return _captions(value.decode("utf-8"))
    if isinstance(value, str):
        caption = value.strip()
        return (caption,) if caption else ()
    return ()


class HOIMotionDataset(Dataset[dict[str, object]]):
    def __init__(
        self,
        data_root: str | Path,
        dataset: str,
        split: str,
        max_frames: int | None,
        normalize: bool,
        seed: int = 42,
        random_crop: bool = True,
        random_caption: bool = False,
        load_obj_bps: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.dataset = dataset
        self.source_datasets = resolve_dataset_sources(dataset)
        self.split = split
        self.max_frames = max_frames
        self.normalize = normalize
        self.rng = random.Random(seed)
        self.random_crop = random_crop
        self.random_caption = random_caption
        self.load_obj_bps = load_obj_bps
        self.mean, self.std = self._load_statistics()
        self.samples = self._discover_samples()
        self._object_categories: tuple[str, ...] | None = None
        if not self.samples:
            raise FileNotFoundError(self._missing_data_message())

    def _load_statistics(self) -> tuple[np.ndarray, np.ndarray]:
        stats_dir = self.data_root / "stats"
        mean_path = stats_dir / f"{self.dataset}_mean.npy"
        std_path = stats_dir / f"{self.dataset}_std.npy"
        if not mean_path.exists() or not std_path.exists():
            raise FileNotFoundError(
                f"Missing normalization statistics: {mean_path} and {std_path}"
            )
        mean = np.load(mean_path).astype(np.float32)
        std = np.load(std_path).astype(np.float32)
        if mean.shape != (195,) or std.shape != (195,):
            raise ValueError(
                f"Expected 195-D statistics, got mean={mean.shape}, std={std.shape}"
            )
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError(
                f"Normalization statistics contain non-finite values: {mean_path}, {std_path}"
            )
        return mean, np.maximum(std, 1e-6)

    def _discover_samples(self) -> list[Path]:
        held_out = self._held_out_sequences()
        samples: list[Path] = []
        missing_directories: list[Path] = []
        for collection in self.source_datasets:
            sequence_dir = self.data_root / collection / "sequences_canonical"
            if not sequence_dir.exists():
                missing_directories.append(sequence_dir)
                continue
            for sequence_path in sorted(sequence_dir.iterdir()):
                archive_path = sequence_path / "data.npz"
                split_key = sequence_path.name
                if collection == "grab":
                    # GRAB's canonical folders append the segment start frame
                    # (for example, s7_cup_pour_1_0), whereas LIGHT's
                    # test_seq_orig.txt stores the parent sequence key
                    # (s7_cup_pour_1).
                    prefix, separator, frame = split_key.rpartition("_")
                    if separator and frame.isdigit():
                        split_key = prefix
                is_held_out = (
                    sequence_path.name in held_out or split_key in held_out
                )
                include = not is_held_out if self.split == "train" else is_held_out
                if include and archive_path.exists():
                    samples.append(archive_path)
        if missing_directories:
            locations = ", ".join(str(path) for path in missing_directories)
            raise FileNotFoundError(
                f"Missing requested HOI source directories: {locations}"
            )
        return samples

    def _held_out_sequences(self) -> set[str]:
        filename = "test_seq.txt"
        if self.split != "train":
            filename = "test_seq_orig.txt"
        path = self.data_root / "stats" / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing split definition: {path}")
        return {line.strip() for line in path.read_text().splitlines() if line.strip()}

    def _missing_data_message(self) -> str:
        locations = ", ".join(
            str(self.data_root / name / "sequences_canonical")
            for name in self.source_datasets
        )
        return f"No HOI sequences found for split={self.split}. Expected data.npz files under: {locations}"

    def __len__(self) -> int:
        return len(self.samples)

    def object_categories(self) -> tuple[str, ...]:
        if self._object_categories is None:
            categories = []
            for archive_path in self.samples:
                with np.load(archive_path, allow_pickle=True) as archive:
                    sequence_name = _archive_text(
                        archive,
                        "seq_name",
                        archive_path.parent.name,
                    )
                categories.append(infer_object_category(sequence_name))
            self._object_categories = tuple(categories)
        return self._object_categories

    def __getitem__(self, index: int) -> dict[str, object]:
        archive_path = self.samples[index]
        with np.load(archive_path, allow_pickle=True) as archive:
            motion = np.asarray(archive["motion"], dtype=np.float32)
            sequence_length = int(np.asarray(archive["length"]).item())
            sequence_name = _archive_text(archive, "seq_name", archive_path.parent.name)
            object_points = (
                np.asarray(archive["obj_points"], dtype=np.float32)
                if "obj_points" in archive.files
                else None
            )
            caption_options = (
                _captions(archive["text"]) if "text" in archive.files else ()
            )
            obj_bps = (
                np.asarray(archive["obj_bps"], dtype=np.float32)
                if self.load_obj_bps and "obj_bps" in archive.files
                else None
            )
        if motion.ndim != 2 or motion.shape[1] != 195:
            raise ValueError(
                f"Expected [time, 195] motion in {archive_path}, got {motion.shape}"
            )
        if not np.isfinite(motion).all():
            raise ValueError(f"Non-finite motion features in {archive_path}")
        if object_points is not None and not np.isfinite(object_points).all():
            raise ValueError(f"Non-finite object points in {archive_path}")
        if obj_bps is not None and not np.isfinite(obj_bps).all():
            raise ValueError(f"Non-finite object BPS features in {archive_path}")
        max_frames = motion.shape[0] if self.max_frames is None else self.max_frames
        length = min(sequence_length, motion.shape[0], max_frames)
        if length < 1:
            raise ValueError(f"Sequence {archive_path} has no valid frames")
        offset_limit = motion.shape[0] - length
        offset = (
            self.rng.randint(0, offset_limit)
            if self.random_crop and self.split == "train" and offset_limit > 0
            else 0
        )
        motion = motion[offset : offset + length]
        raw_motion = motion.copy()
        if self.normalize:
            motion = (motion - self.mean) / self.std
        caption = (
            self.rng.choice(caption_options)
            if self.random_caption and caption_options
            else None
        )
        if caption is None and caption_options:
            caption = caption_options[0]
        return {
            "motion": torch.from_numpy(motion),
            "motion_raw": torch.from_numpy(raw_motion),
            "length": length,
            "sequence_name": sequence_name,
            "collection": archive_path.parents[2].name,
            "archive_path": str(archive_path),
            "object_points": None
            if object_points is None
            else torch.from_numpy(object_points),
            "obj_bps": None if obj_bps is None else torch.from_numpy(obj_bps),
            "caption": caption,
            "caption_options": caption_options,
        }


def collate_hoi_motion(batch: list[dict[str, object]]) -> dict[str, object]:
    lengths = torch.tensor([int(item["length"]) for item in batch], dtype=torch.long)
    max_length = int(lengths.max().item())
    motion = torch.zeros(len(batch), max_length, 195, dtype=torch.float32)
    motion_raw = torch.zeros_like(motion)
    for index, item in enumerate(batch):
        sequence = item["motion"]
        raw_sequence = item["motion_raw"]
        if not isinstance(sequence, torch.Tensor):
            raise TypeError("Dataset motion must be a tensor")
        if not isinstance(raw_sequence, torch.Tensor):
            raise TypeError("Dataset raw motion must be a tensor")
        motion[index, : sequence.shape[0]] = sequence
        motion_raw[index, : raw_sequence.shape[0]] = raw_sequence
    collated = {
        "motion": motion,
        "motion_raw": motion_raw,
        "lengths": lengths,
        "sequence_names": [str(item["sequence_name"]) for item in batch],
        "collections": [str(item["collection"]) for item in batch],
        "archive_paths": [str(item["archive_path"]) for item in batch],
    }
    object_points = [item["object_points"] for item in batch]
    if all(isinstance(points, torch.Tensor) for points in object_points):
        collated["object_points"] = torch.stack(object_points)
    obj_bps = [item["obj_bps"] for item in batch]
    if all(isinstance(bps, torch.Tensor) for bps in obj_bps):
        collated["obj_bps"] = torch.stack(obj_bps)
    captions = [item["caption"] for item in batch]
    if all(isinstance(caption, str) and caption for caption in captions):
        collated["captions"] = [str(caption) for caption in captions]
    collated["caption_options"] = [tuple(item["caption_options"]) for item in batch]
    return collated


def build_hoi_loader(
    data_root: str | Path,
    dataset: str,
    split: str,
    batch_size: int,
    max_frames: int | None,
    normalize: bool,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
    seed: int = 42,
    random_crop: bool = True,
    random_caption: bool = False,
    load_obj_bps: bool = False,
    continuous: bool = False,
    pair_object_categories: bool = False,
) -> DataLoader:
    dataset_instance = HOIMotionDataset(
        data_root=data_root,
        dataset=dataset,
        split=split,
        max_frames=max_frames,
        normalize=normalize,
        seed=seed,
        random_crop=random_crop,
        random_caption=random_caption,
        load_obj_bps=load_obj_bps,
    )
    loader_kwargs: dict[str, object] = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": collate_hoi_motion,
    }
    if pair_object_categories:
        if not shuffle:
            raise ValueError(
                "Object-paired batches are only supported for shuffled training loaders"
            )
        loader_kwargs["batch_sampler"] = ObjectPairedBatchSampler(
            dataset_instance.object_categories(),
            batch_size,
            drop_last,
            seed,
        )
    else:
        loader_kwargs.update(
            {
                "batch_size": batch_size,
                "shuffle": shuffle,
                "drop_last": drop_last,
            }
        )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    loader_class = ContinuousDataLoader if continuous else DataLoader
    return loader_class(dataset_instance, **loader_kwargs)
