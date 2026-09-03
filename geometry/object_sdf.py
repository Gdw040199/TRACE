# Adapted from LIGHT's evaluation/light_protocol_metrics.py object-SDF sampling implementation.
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as functional


class ObjectSDFCache:
    """GPU cache for LIGHT object SDFs; queried distances remain differentiable in point coordinates."""

    def __init__(
        self,
        data_root: str | Path,
        device: torch.device,
        max_cached_objects: int = 16,
    ) -> None:
        self.data_root = Path(data_root)
        self.device = device
        self.max_cached_objects = max_cached_objects
        self._assets: OrderedDict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()

    def query_batch(
        self,
        object_frame_points: torch.Tensor,
        collections: Sequence[str],
        sequence_names: Sequence[str],
        strict: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if object_frame_points.ndim != 4 or object_frame_points.shape[-1] != 3:
            raise ValueError(f"Expected object-frame points [B, T, N, 3], got {tuple(object_frame_points.shape)}")
        batch_size, frame_count, point_count, _ = object_frame_points.shape
        if len(collections) != batch_size or len(sequence_names) != batch_size:
            raise ValueError("SDF metadata must contain one collection and sequence name per sample")

        distances = object_frame_points.new_zeros((batch_size, frame_count, point_count))
        valid = torch.zeros(batch_size, dtype=torch.bool, device=object_frame_points.device)
        for sample_index, (collection, sequence_name) in enumerate(zip(collections, sequence_names)):
            try:
                sdf, centroid, extents = self._get_asset(collection, sequence_name)
            except FileNotFoundError:
                if strict:
                    raise
                continue
            distances[sample_index] = self._sample(
                sdf,
                centroid,
                extents,
                object_frame_points[sample_index],
            )
            valid[sample_index] = True
        return distances, valid

    def _get_asset(self, collection: str, sequence_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dataset = collection.split("_")[0]
        object_name = sequence_name.rsplit("_", 1)[-1]
        key = (dataset, object_name)
        cached = self._assets.get(key)
        if cached is not None:
            self._assets.move_to_end(key)
            return cached

        sdf_path = self.data_root / dataset / "objects" / object_name / f"{object_name}_sdf.npz"
        if not sdf_path.is_file():
            raise FileNotFoundError(f"Missing object SDF: {sdf_path}")
        with np.load(sdf_path) as payload:
            asset = (
                torch.as_tensor(payload["sdf"], dtype=torch.float32, device=self.device),
                torch.as_tensor(payload["centroid"], dtype=torch.float32, device=self.device),
                torch.as_tensor(payload["extents"], dtype=torch.float32, device=self.device),
            )
        self._assets[key] = asset
        while len(self._assets) > self.max_cached_objects:
            self._assets.popitem(last=False)
        return asset

    @staticmethod
    def _sample(
        sdf: torch.Tensor,
        centroid: torch.Tensor,
        extents: torch.Tensor,
        points: torch.Tensor,
    ) -> torch.Tensor:
        normalized_points = (points - centroid) * (2.0 / extents.max().clamp_min(1e-8))
        grid = normalized_points[..., (2, 1, 0)].unsqueeze(0).unsqueeze(2)
        sampled = functional.grid_sample(
            sdf.unsqueeze(0).unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.squeeze(0).squeeze(0).squeeze(1) * (extents.max() * 0.5)
