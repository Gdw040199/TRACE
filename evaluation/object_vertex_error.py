# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/eval/eval_t2hoi.py
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from geometry import rotation_6d_to_matrix
from model.latent_hoi.layout import HOIStreamLayout


class ObjectVertexError:
    def __init__(self, data_root: str | Path, device: torch.device) -> None:
        try:
            import trimesh  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Object vertex evaluation requires trimesh; install requirements.txt") from error
        self.data_root = Path(data_root)
        self.device = device
        self.layout = HOIStreamLayout()
        self._vertices: dict[tuple[str, str], torch.Tensor] = {}

    def _load_vertices(self, collection: str, sequence_name: str) -> torch.Tensor:
        object_name = sequence_name.rsplit("_", 1)[-1]
        dataset_name = sequence_name.rsplit("_", 1)[0].split("_")[0]
        key = (collection, object_name)
        if key not in self._vertices:
            candidates = (
                self.data_root / collection / "objects" / object_name / f"{object_name}.obj",
                self.data_root / dataset_name / "objects" / object_name / f"{object_name}.obj",
            )
            path = next((candidate for candidate in candidates if candidate.exists()), None)
            if path is None:
                raise FileNotFoundError(f"LIGHT object mesh is missing: {candidates[0]}")
            import trimesh

            mesh = trimesh.load(path)
            if not isinstance(mesh, trimesh.Trimesh):
                raise TypeError(f"LIGHT object mesh must load as a single Trimesh: {path}")
            self._vertices[key] = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)).to(self.device)
        return self._vertices[key]

    def evaluate(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        lengths: torch.Tensor,
        collections: Sequence[str],
        sequence_names: Sequence[str],
    ) -> float:
        error_sum, count = self.accumulate(prediction, target, lengths, collections, sequence_names)
        return float((error_sum / max(count, 1) * 100.0).detach().cpu())

    def accumulate(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        lengths: torch.Tensor,
        collections: Sequence[str],
        sequence_names: Sequence[str],
    ) -> tuple[torch.Tensor, int]:
        prediction_rotation = rotation_6d_to_matrix(prediction[..., self.layout.object_start : self.layout.object_rotation_end])
        target_rotation = rotation_6d_to_matrix(target[..., self.layout.object_start : self.layout.object_rotation_end])
        prediction_translation = prediction[..., self.layout.object_rotation_end : self.layout.object_end]
        target_translation = target[..., self.layout.object_rotation_end : self.layout.object_end]
        error_sum = prediction.new_zeros(())
        count = 0
        for index, length in enumerate(lengths.detach().cpu().tolist()):
            vertices = self._load_vertices(collections[index], sequence_names[index])
            length = int(length)
            prediction_vertices = torch.matmul(vertices, prediction_rotation[index, :length].transpose(-1, -2))
            prediction_vertices = prediction_vertices + prediction_translation[index, :length, None, :]
            target_vertices = torch.matmul(vertices, target_rotation[index, :length].transpose(-1, -2))
            target_vertices = target_vertices + target_translation[index, :length, None, :]
            error_sum = error_sum + torch.linalg.vector_norm(prediction_vertices - target_vertices, dim=-1).sum()
            count += length * vertices.shape[0]
        return error_sum, count
