# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/utils/eval_t2m_utils.py
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F


LIGHT_CONTACT_REGIONS = (
    ("body", tuple(range(22))),
    ("finger_joints", tuple(range(22, 52))),
    ("left_fingers", tuple(range(22, 37))),
    ("right_fingers", tuple(range(37, 52))),
    ("wrists", (20, 21)),
    ("arms", (16, 17, 18, 19, 20, 21)),
    ("torso", (0, 3, 6, 9, 12, 13, 14, 15)),
    ("lower_body", (1, 2, 4, 5, 7, 8, 10, 11)),
)


def light_diversity(embeddings: np.ndarray, pair_count: int, seed: int = 42) -> float:
    if len(embeddings) < 2:
        raise ValueError("LIGHT Diversity requires at least two sequences")
    rng = np.random.default_rng(seed)
    count = min(pair_count, len(embeddings))
    first = rng.choice(len(embeddings), count, replace=False)
    second = rng.choice(len(embeddings), count, replace=False)
    return float(np.linalg.norm(embeddings[first] - embeddings[second], axis=1).mean())


def light_matching_score(text_embeddings: np.ndarray, motion_embeddings: np.ndarray) -> float:
    if text_embeddings.shape != motion_embeddings.shape:
        raise ValueError("LIGHT Matching Score requires paired text and motion embeddings")
    return float(np.linalg.norm(text_embeddings - motion_embeddings, axis=1).mean())


def transform_object_points(
    points: torch.Tensor,
    rotations: torch.Tensor,
    translations: torch.Tensor,
) -> torch.Tensor:
    return torch.matmul(points[:, None], rotations.transpose(-1, -2)) + translations[:, :, None, :]


def _safe_binary_metrics(target: torch.Tensor, prediction: torch.Tensor) -> dict[str, torch.Tensor]:
    target, prediction = target.bool(), prediction.bool()
    true_positive = (target & prediction).sum().float()
    false_positive = ((~target) & prediction).sum().float()
    false_negative = (target & (~prediction)).sum().float()
    true_negative = ((~target) & (~prediction)).sum().float()
    empty = (true_positive == 0) & (false_positive == 0) & (false_negative == 0)
    zero = torch.zeros((), device=target.device)
    one = torch.ones((), device=target.device)
    precision = torch.where(true_positive + false_positive > 0, true_positive / (true_positive + false_positive), torch.where(empty, one, zero))
    recall = torch.where(true_positive + false_negative > 0, true_positive / (true_positive + false_negative), torch.where(empty, one, zero))
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall), torch.where(empty, one, zero))
    accuracy = (true_positive + true_negative) / (true_positive + true_negative + false_positive + false_negative)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def _contact_metrics_single(
    target_joints: torch.Tensor,
    target_object_points: torch.Tensor,
    prediction_joints: torch.Tensor,
    prediction_object_points: torch.Tensor,
    threshold_m: float = 0.05,
) -> dict[str, float]:
    target_distance = torch.cdist(target_joints, target_object_points).amin(dim=-1)
    prediction_distance = torch.cdist(prediction_joints, prediction_object_points).amin(dim=-1)
    target_contact = target_distance < threshold_m
    prediction_contact = prediction_distance < threshold_m
    all_metrics = _safe_binary_metrics(target_contact, prediction_contact)
    target_hand_contact = target_distance[:, -30:].amin(dim=1, keepdim=True) < threshold_m
    prediction_hand_contact = prediction_distance[:, -30:].amin(dim=1, keepdim=True) < threshold_m
    hand_metrics = _safe_binary_metrics(target_hand_contact, prediction_hand_contact)
    result = {
        "contact_gt_percent": target_contact.float().mean(),
        "contact_percent": prediction_contact.float().mean(),
        "contact_gt_percent_hand": target_hand_contact.float().mean(),
        "contact_percent_hand": prediction_hand_contact.float().mean(),
    }
    result.update({f"contact_{key}": value for key, value in all_metrics.items()})
    result.update({f"contact_{key}_hand": value for key, value in hand_metrics.items()})
    return {key: float(value.cpu()) for key, value in result.items()}


def light_contact_metrics(
    target_joints: torch.Tensor,
    target_object_points: torch.Tensor,
    prediction_joints: torch.Tensor,
    prediction_object_points: torch.Tensor,
    lengths: torch.Tensor,
) -> dict[str, float]:
    values = []
    for index, length in enumerate(lengths.detach().cpu().tolist()):
        official_length = max(int(length) - 4, 1)
        values.append(
            _contact_metrics_single(
                target_joints[index, :official_length],
                target_object_points[index, :official_length],
                prediction_joints[index, :official_length],
                prediction_object_points[index, :official_length],
            )
        )
    return {key: float(np.mean([value[key] for value in values])) for key in values[0]}


def light_contact_metrics_for_joints(
    target_joints: torch.Tensor,
    target_object_points: torch.Tensor,
    prediction_joints: torch.Tensor,
    prediction_object_points: torch.Tensor,
    lengths: torch.Tensor,
    joint_indices: Sequence[int],
) -> dict[str, float]:
    indices = torch.as_tensor(tuple(joint_indices), device=target_joints.device, dtype=torch.long)
    if indices.ndim != 1 or indices.numel() < 1:
        raise ValueError("Contact metric requires at least one joint index")
    return light_contact_metrics(
        target_joints.index_select(2, indices),
        target_object_points,
        prediction_joints.index_select(2, indices),
        prediction_object_points,
        lengths,
    )


def light_contact_region_metrics(
    target_joints: torch.Tensor,
    target_object_points: torch.Tensor,
    prediction_joints: torch.Tensor,
    prediction_object_points: torch.Tensor,
    lengths: torch.Tensor,
) -> dict[str, float]:
    values: dict[str, list[dict[str, float]]] = {name: [] for name, _ in LIGHT_CONTACT_REGIONS}
    for sequence_index, length in enumerate(lengths.detach().cpu().tolist()):
        official_length = max(int(length) - 4, 1)
        target_distance = torch.cdist(
            target_joints[sequence_index, :official_length],
            target_object_points[sequence_index, :official_length],
        ).amin(dim=-1)
        prediction_distance = torch.cdist(
            prediction_joints[sequence_index, :official_length],
            prediction_object_points[sequence_index, :official_length],
        ).amin(dim=-1)
        for name, joint_indices in LIGHT_CONTACT_REGIONS:
            indices = torch.as_tensor(joint_indices, device=target_joints.device, dtype=torch.long)
            target_contact = target_distance.index_select(-1, indices) < 0.05
            prediction_contact = prediction_distance.index_select(-1, indices) < 0.05
            metrics = _safe_binary_metrics(target_contact, prediction_contact)
            values[name].append(
                {
                    "gt_percent": float(target_contact.float().mean().cpu()),
                    "percent": float(prediction_contact.float().mean().cpu()),
                    **{key: float(value.cpu()) for key, value in metrics.items()},
                }
            )
    output: dict[str, float] = {}
    for name, region_values in values.items():
        for metric_name in region_values[0]:
            output[f"contact_region_{name}_{metric_name}"] = float(
                np.mean([value[metric_name] for value in region_values])
            )
    return output


def light_foot_skating_ratio(
    joints: torch.Tensor,
    lengths: torch.Tensor,
    protocol_frames: int | None = None,
) -> float:
    try:
        from scipy.ndimage import uniform_filter1d
    except ImportError as error:
        raise RuntimeError("LIGHT foot-skating evaluation requires scipy; install requirements.txt") from error
    frame_count = int(protocol_frames or joints.shape[1])
    if frame_count < 2:
        return 0.0
    motion = np.zeros((joints.shape[0], frame_count, joints.shape[2], 3), dtype=np.float32)
    source = joints.detach().cpu().numpy()
    copy_frames = min(frame_count, source.shape[1])
    motion[:, :copy_frames] = source[:, :copy_frames]
    feet = motion[:, :, [10, 11]].transpose(0, 2, 3, 1)
    plane_velocity = np.linalg.norm(feet[:, :, [0, 2], 1:] - feet[:, :, [0, 2], :-1], axis=2) * 30.0
    average_velocity = uniform_filter1d(plane_velocity, axis=-1, size=5, mode="constant", origin=0)
    feet_contact = np.logical_and(feet[:, :, 1, :-1] < 0.05, feet[:, :, 1, 1:] < 0.05)
    skating = np.logical_and(feet_contact, plane_velocity > 0.50)
    skating = np.logical_and(skating, average_velocity > 0.50)
    skating = np.logical_or(skating[:, 0], skating[:, 1])
    valid = np.arange(frame_count - 1)[None] < lengths.detach().cpu().numpy()[:, None]
    return float((skating * valid).sum(axis=1).mean() / (frame_count - 1))


class LIGHTJointSDFPenetration:
    def __init__(self, data_root: str | Path, device: torch.device) -> None:
        self.data_root = Path(data_root)
        self.device = device
        self._cache: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _sdf(self, collection: str, sequence_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dataset = collection.split("_")[0]
        object_name = sequence_name.rsplit("_", 1)[-1]
        key = (dataset, object_name)
        if key not in self._cache:
            path = self.data_root / dataset / "objects" / object_name / f"{object_name}_sdf.npz"
            if not path.exists():
                raise FileNotFoundError(f"LIGHT SDF asset is missing: {path}")
            with np.load(path) as archive:
                self._cache[key] = (
                    torch.from_numpy(np.asarray(archive["sdf"], dtype=np.float32)).to(self.device),
                    torch.from_numpy(np.asarray(archive["centroid"], dtype=np.float32)).to(self.device),
                    torch.from_numpy(np.asarray(archive["extents"], dtype=np.float32)).to(self.device),
                )
        return self._cache[key]

    def _sequence_score(
        self,
        joints: torch.Tensor,
        rotation: torch.Tensor,
        translation: torch.Tensor,
        collection: str,
        sequence_name: str,
    ) -> torch.Tensor:
        sdf, centroid, extents = self._sdf(collection, sequence_name)
        object_frame_joints = torch.matmul(joints - translation[:, None, :], rotation)
        normalized = (object_frame_joints - centroid.view(1, 1, 3)) * 2.0 / extents.max()
        grid = normalized[..., [2, 1, 0]].unsqueeze(0).unsqueeze(2)
        distances = F.grid_sample(sdf.view(1, 1, *sdf.shape), grid, padding_mode="border", align_corners=True)
        distances = distances[0, 0, :, 0] * extents.max() * 0.5
        return distances.minimum(torch.zeros_like(distances)).abs().mean()

    def evaluate(
        self,
        joints: torch.Tensor,
        rotations: torch.Tensor,
        translations: torch.Tensor,
        lengths: torch.Tensor,
        collections: Sequence[str],
        sequence_names: Sequence[str],
    ) -> float:
        scores = []
        for index, length in enumerate(lengths.detach().cpu().tolist()):
            official_length = max(int(length) - 4, 1)
            scores.append(
                self._sequence_score(
                    joints[index, :official_length], rotations[index, :official_length], translations[index, :official_length],
                    collections[index], sequence_names[index],
                )
            )
        return float(torch.stack(scores).mean().detach().cpu())
