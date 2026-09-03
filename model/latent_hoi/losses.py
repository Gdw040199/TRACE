# Project losses for the LIGHT 195-D split HOI representation.
from __future__ import annotations

import torch
from torch.nn import functional as functional

from geometry import rotation_6d_to_matrix

from .temporal import temporal_mask


BODY_EDGES = (
    (0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8),
    (6, 9), (7, 10), (8, 11), (9, 12), (9, 13), (9, 14), (12, 15),
    (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21),
)


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((prediction - target).abs() * mask.unsqueeze(-1)).sum() / (
        mask.sum().clamp_min(1) * prediction.shape[-1]
    )


def masked_smooth_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = functional.smooth_l1_loss(prediction, target, reduction="none")
    return (values * mask.unsqueeze(-1)).sum() / (mask.sum().clamp_min(1) * prediction.shape[-1])


def masked_scalar_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1)


def denormalize(motion: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return motion * std.view(1, 1, -1) + mean.view(1, 1, -1)


def object_rotation_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    predicted_rotation = rotation_6d_to_matrix(prediction[..., :6])
    target_rotation = rotation_6d_to_matrix(target[..., :6])
    relative = predicted_rotation.transpose(-1, -2) @ target_rotation
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return masked_scalar_mean(1.0 - cosine, mask)


def velocity_loss(prediction: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    if prediction.shape[1] < 2:
        return prediction.new_zeros(())
    step_mask = temporal_mask((lengths - 1).clamp_min(0), prediction.shape[1] - 1)
    return masked_smooth_l1(
        prediction[:, 1:] - prediction[:, :-1], target[:, 1:] - target[:, :-1], step_mask
    )


def body_kinematic_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prediction_joints = prediction[..., :66].reshape(*prediction.shape[:2], 22, 3)
    target_joints = target[..., :66].reshape(*target.shape[:2], 22, 3)
    parents = torch.tensor([edge[0] for edge in BODY_EDGES], device=prediction.device)
    children = torch.tensor([edge[1] for edge in BODY_EDGES], device=prediction.device)
    prediction_bones = prediction_joints[..., children, :] - prediction_joints[..., parents, :]
    target_bones = target_joints[..., children, :] - target_joints[..., parents, :]
    return masked_smooth_l1(prediction_bones.flatten(start_dim=-2), target_bones.flatten(start_dim=-2), mask)
