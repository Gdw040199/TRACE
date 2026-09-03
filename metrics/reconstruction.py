# Project reconstruction metrics for the LIGHT 195-D motion representation.
from __future__ import annotations

from typing import Mapping

import torch

from geometry import rotation_6d_to_matrix
from model.latent_hoi.losses import BODY_EDGES
from model.latent_hoi.layout import HOIStreamLayout
from model.latent_hoi.temporal import temporal_mask


def _masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((prediction - target).abs() * mask.unsqueeze(-1)).sum() / (
        mask.sum().clamp_min(1) * prediction.shape[-1]
    )


def _masked_scalar_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1)


def _masked_joint_l2(points: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    distances = torch.linalg.vector_norm(points - targets, dim=-1)
    return (distances * mask.unsqueeze(-1)).sum() / (mask.sum().clamp_min(1) * distances.shape[-1])


def _velocity_l1(prediction: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    if prediction.shape[1] < 2:
        return prediction.new_zeros(())
    step_lengths = (lengths - 1).clamp_min(0)
    mask = temporal_mask(step_lengths, prediction.shape[1] - 1)
    return _masked_l1(prediction[:, 1:] - prediction[:, :-1], target[:, 1:] - target[:, :-1], mask)


def _velocity_joint_l2(prediction: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    if prediction.shape[1] < 2:
        return prediction.new_zeros(())
    mask = temporal_mask((lengths - 1).clamp_min(0), prediction.shape[1] - 1)
    return _masked_joint_l2(prediction[:, 1:] - prediction[:, :-1], target[:, 1:] - target[:, :-1], mask)


def _denormalize(motion: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return motion * std.view(1, 1, -1) + mean.view(1, 1, -1)


def _body_bone_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prediction_joints = prediction[..., :66].reshape(*prediction.shape[:2], 22, 3)
    target_joints = target[..., :66].reshape(*target.shape[:2], 22, 3)
    parents = torch.tensor([edge[0] for edge in BODY_EDGES], device=prediction.device)
    children = torch.tensor([edge[1] for edge in BODY_EDGES], device=prediction.device)
    prediction_bones = prediction_joints[..., children, :] - prediction_joints[..., parents, :]
    target_bones = target_joints[..., children, :] - target_joints[..., parents, :]
    return _masked_l1(prediction_bones.flatten(start_dim=-2), target_bones.flatten(start_dim=-2), mask)


def reconstruction_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    lengths: torch.Tensor,
    layout: HOIStreamLayout,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    mask = temporal_mask(lengths, prediction.shape[1])
    predicted_streams = layout.split(prediction)
    target_streams = layout.split(target)
    metrics = {
        "normalized_body_l1": _masked_l1(predicted_streams["body"], target_streams["body"], mask),
        "normalized_hand_l1": _masked_l1(predicted_streams["hand"], target_streams["hand"], mask),
        "normalized_object_l1": _masked_l1(predicted_streams["object"], target_streams["object"], mask),
        "normalized_velocity_l1": _velocity_l1(prediction, target, lengths),
    }
    if mean is None or std is None:
        return metrics

    raw_prediction = _denormalize(prediction.float(), mean.float(), std.float())
    raw_target = _denormalize(target.float(), mean.float(), std.float())
    raw_prediction_streams = layout.split(raw_prediction)
    raw_target_streams = layout.split(raw_target)
    prediction_body = raw_prediction_streams["body"].reshape(*raw_prediction.shape[:2], 22, 3)
    target_body = raw_target_streams["body"].reshape(*raw_target.shape[:2], 22, 3)
    prediction_hand = raw_prediction_streams["hand"][..., :90].reshape(*raw_prediction.shape[:2], 30, 3)
    target_hand = raw_target_streams["hand"][..., :90].reshape(*raw_target.shape[:2], 30, 3)
    prediction_human = torch.cat((prediction_body, prediction_hand), dim=-2)
    target_human = torch.cat((target_body, target_hand), dim=-2)
    prediction_translation = raw_prediction_streams["object"][..., 6:]
    target_translation = raw_target_streams["object"][..., 6:]
    metrics.update(
        {
            "body_position_l1_m": _masked_l1(
                raw_prediction_streams["body"], raw_target_streams["body"], mask
            ),
            "hand_position_l1_m": _masked_l1(
                raw_prediction_streams["hand"][..., :90], raw_target_streams["hand"][..., :90], mask
            ),
            "object_translation_l1_m": _masked_l1(
                raw_prediction_streams["object"][..., 6:], raw_target_streams["object"][..., 6:], mask
            ),
            "body_bone_vector_l1_m": _body_bone_l1(raw_prediction, raw_target, mask),
            "body_mpjpe_mm": _masked_joint_l2(prediction_body, target_body, mask) * 1000.0,
            "hand_mpjpe_mm": _masked_joint_l2(prediction_hand, target_hand, mask) * 1000.0,
            "object_translation_error_cm": _masked_joint_l2(
                prediction_translation.unsqueeze(-2), target_translation.unsqueeze(-2), mask
            ) * 100.0,
            "human_velocity_error_mm_per_frame": _velocity_joint_l2(
                prediction_human, target_human, lengths
            ) * 1000.0,
            "object_velocity_error_cm_per_frame": _velocity_joint_l2(
                prediction_translation.unsqueeze(-2), target_translation.unsqueeze(-2), lengths
            ) * 100.0,
        }
    )
    pred_rotation = rotation_6d_to_matrix(raw_prediction_streams["object"][..., :6])
    target_rotation = rotation_6d_to_matrix(raw_target_streams["object"][..., :6])
    relative_rotation = pred_rotation.transpose(-1, -2) @ target_rotation
    cosine = ((relative_rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    metrics["object_rotation_geodesic_deg"] = torch.rad2deg(_masked_scalar_mean(torch.acos(cosine), mask))
    prediction_relative_human = torch.matmul(
        prediction_human - prediction_translation.unsqueeze(-2), pred_rotation
    )
    target_relative_human = torch.matmul(target_human - target_translation.unsqueeze(-2), target_rotation)
    metrics["hoi_relative_mpjpe_mm"] = _masked_joint_l2(
        prediction_relative_human, target_relative_human, mask
    ) * 1000.0
    metrics["hand_object_relative_mpjpe_mm"] = _masked_joint_l2(
        prediction_relative_human[..., -30:, :], target_relative_human[..., -30:, :], mask
    ) * 1000.0
    return metrics
