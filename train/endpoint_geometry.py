# Adapted from LIGHT's contact/SDF protocol and conditional-flow clean-endpoint reconstruction.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as functional

from geometry.body_proxy import (
    BodyProxyRadii,
    build_full_body_anchors,
    capsule_union_signed_distance,
)
from geometry.object_sdf import ObjectSDFCache
from geometry.rotation import rotation_6d_to_matrix
from model.hoi_flow.streams import STREAMS
from model.latent_hoi.vae import SplitTemporalVAE
from train.online_latents import StreamLatentNormalizer


@dataclass(frozen=True)
class EndpointGeometryConfig:
    batch_size: int = 32
    window_frames: int = 64
    flow_time_min: float = 0.2
    flow_time_max: float = 0.8
    contact_threshold_m: float = 0.05
    contact_softness_m: float = 0.01
    contact_bce_weight: float = 0.005
    contact_dice_weight: float = 0.010
    contact_positive_weight: float = 3.0
    anchor_weight: float = 0.010
    episode_weight: float = 0.005
    anchor_scale_m: float = 0.05
    episode_scale_m: float = 0.02
    episode_strides: tuple[int, ...] = (1, 4, 8)
    body_to_object_weight: float = 0.0
    object_to_body_weight: float = 0.0
    contact_warmup_fraction: float = 0.10
    penetration_start_fraction: float = 0.10
    penetration_ramp_fraction: float = 0.10
    penetration_tolerance_m: float = 0.003
    object_topk_fraction: float = 0.05
    require_sdf: bool = False
    body_radius_m: float = 0.045
    torso_radius_m: float = 0.100
    hand_radius_m: float = 0.018
    body_completion_weight: float = 0.010
    hand_completion_weight: float = 0.010
    object_completion_weight: float = 0.010
    body_completion_scale_m: float = 0.050
    hand_completion_scale_m: float = 0.050
    object_completion_scale_m: float = 0.100


class EndpointGeometryLoss:
    """HOI geometry losses on the clean flow endpoint decoded through the frozen VAE."""

    def __init__(
        self,
        config: EndpointGeometryConfig,
        vae: SplitTemporalVAE,
        normalizer: StreamLatentNormalizer,
        data_root: str,
        device: torch.device,
    ) -> None:
        self.config = config
        self.vae = vae
        self.normalizer = normalizer
        self.sdf_cache = ObjectSDFCache(data_root, device)
        self.proxy_radii = BodyProxyRadii(
            body_radius_m=config.body_radius_m,
            torso_radius_m=config.torso_radius_m,
            hand_radius_m=config.hand_radius_m,
        )
        self.total_steps = 1

    def set_total_steps(self, total_steps: int) -> None:
        self.total_steps = max(int(total_steps), 1)

    def __call__(
        self,
        prediction: Mapping[str, torch.Tensor],
        path: Mapping[str, torch.Tensor],
        timestep: torch.Tensor,
        normalized_motion: torch.Tensor,
        frame_lengths: torch.Tensor,
        object_points: torch.Tensor | None,
        collections: Sequence[str],
        sequence_names: Sequence[str],
        global_step: int,
        observation_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zero = prediction["body"].new_zeros(())
        empty_metrics = self._empty_metrics(zero)
        if object_points is None:
            raise ValueError(
                "Endpoint geometry requires canonical object surface points in the training batch"
            )

        selected = self._select_flow_samples(timestep)
        if selected.numel() == 0:
            return zero, empty_metrics

        selected_time = timestep.index_select(0, selected).view(-1, 1, 1).float()
        clean_latents: dict[str, torch.Tensor] = {}
        if observation_mask is not None:
            expected = (timestep.shape[0], len(STREAMS))
            if (
                observation_mask.shape != expected
                or observation_mask.dtype != torch.bool
            ):
                raise ValueError(
                    f"Endpoint geometry expected boolean observation mask {expected}"
                )
            selected_observed = observation_mask.index_select(0, selected)
        else:
            selected_observed = None
        for stream_index, stream in enumerate(STREAMS):
            selected_path = path[stream].index_select(0, selected).float()
            endpoint = (
                selected_path
                + (1.0 - selected_time)
                * prediction[stream].index_select(0, selected).float()
            )
            if selected_observed is not None:
                endpoint = torch.where(
                    selected_observed[:, stream_index, None, None],
                    selected_path,
                    endpoint,
                )
            clean_latents[stream] = endpoint
        denormalized_latents = self.normalizer.denormalize(clean_latents)
        decoded_normalized = self.vae.decode(
            denormalized_latents, target_length=normalized_motion.shape[1]
        ).float()
        predicted_motion = self._motion_to_world(decoded_normalized)
        target_motion = self._motion_to_world(
            normalized_motion.index_select(0, selected).float()
        )

        selected_lengths = frame_lengths.index_select(0, selected)
        selected_points = object_points.index_select(0, selected).float()
        selected_collections = [collections[index] for index in selected.tolist()]
        selected_sequences = [sequence_names[index] for index in selected.tolist()]
        window_indices, valid_frames = self._choose_contact_aware_windows(
            target_motion,
            selected_points,
            selected_lengths,
        )
        target_motion = self._gather_windows(target_motion, window_indices)
        predicted_motion = self._gather_windows(predicted_motion, window_indices)

        target_joints, target_rotation, target_translation = self._split_motion(
            target_motion
        )
        (
            predicted_joints,
            predicted_rotation,
            predicted_translation,
        ) = self._split_motion(predicted_motion)
        target_object_points = self._object_points_world(
            selected_points, target_rotation, target_translation
        )
        predicted_object_points = self._object_points_world(
            selected_points, predicted_rotation, predicted_translation
        )

        target_anchors, anchor_radii = build_full_body_anchors(
            target_joints, self.proxy_radii
        )
        predicted_anchors, _ = build_full_body_anchors(
            predicted_joints, self.proxy_radii
        )
        contact_bce, contact_dice, contact_metrics = self._official_contact_losses(
            target_joints,
            target_object_points,
            predicted_joints,
            predicted_object_points,
            valid_frames,
        )
        contact_weights = self._contact_weights(
            target_anchors, target_object_points, valid_frames
        )
        (
            body_completion_loss,
            hand_completion_loss,
            object_completion_loss,
        ) = self._completion_losses(
            predicted_joints,
            target_joints,
            predicted_object_points,
            target_object_points,
            predicted_translation,
            target_translation,
            valid_frames,
            selected_observed,
        )
        anchor_loss = self._anchor_loss(
            predicted_anchors,
            target_anchors,
            predicted_rotation,
            predicted_translation,
            target_rotation,
            target_translation,
            contact_weights,
        )
        episode_loss = self._episode_loss(
            predicted_anchors,
            target_anchors,
            predicted_rotation,
            predicted_translation,
            target_rotation,
            target_translation,
            contact_weights,
            valid_frames,
        )
        body_to_object_loss = zero
        sdf_valid = zero
        if self.config.body_to_object_weight > 0.0:
            body_to_object_loss, sdf_valid = self._body_to_object_penetration(
                predicted_anchors,
                anchor_radii,
                predicted_rotation,
                predicted_translation,
                valid_frames,
                selected_collections,
                selected_sequences,
            )
        object_to_body_loss = zero
        if self.config.object_to_body_weight > 0.0:
            object_to_body_loss = self._object_to_body_penetration(
                predicted_object_points,
                predicted_joints,
                valid_frames,
            )

        contact_scale, penetration_scale = self._loss_scales(global_step)
        total = contact_scale * (
            self.config.contact_bce_weight * contact_bce
            + self.config.contact_dice_weight * contact_dice
            + self.config.anchor_weight * anchor_loss
            + self.config.episode_weight * episode_loss
        ) + penetration_scale * (
            self.config.body_to_object_weight * body_to_object_loss
            + self.config.object_to_body_weight * object_to_body_loss
        ) + (
            self.config.body_completion_weight * body_completion_loss
            + self.config.hand_completion_weight * hand_completion_loss
            + self.config.object_completion_weight * object_completion_loss
        )
        return total, {
            "geometry": total.detach(),
            "geometry_contact_bce": contact_bce.detach(),
            "geometry_contact_dice": contact_dice.detach(),
            "geometry_anchor": anchor_loss.detach(),
            "geometry_episode": episode_loss.detach(),
            "geometry_body_to_object": body_to_object_loss.detach(),
            "geometry_object_to_body": object_to_body_loss.detach(),
            "geometry_body_completion": body_completion_loss.detach(),
            "geometry_hand_completion": hand_completion_loss.detach(),
            "geometry_object_completion": object_completion_loss.detach(),
            "geometry_contact_scale": zero.new_tensor(contact_scale),
            "geometry_penetration_scale": zero.new_tensor(penetration_scale),
            "geometry_sdf_valid_fraction": sdf_valid.detach(),
            "geometry_contact_anchor_fraction": (contact_weights > 0.5)
            .float()
            .mean()
            .detach(),
            **{name: value.detach() for name, value in contact_metrics.items()},
        }

    def _completion_losses(
        self,
        predicted_joints: torch.Tensor,
        target_joints: torch.Tensor,
        predicted_object_points: torch.Tensor,
        target_object_points: torch.Tensor,
        predicted_translation: torch.Tensor,
        target_translation: torch.Tensor,
        valid_frames: torch.Tensor,
        observed: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = predicted_joints.new_zeros(())
        if observed is None:
            return zero, zero, zero
        completion = observed.sum(dim=1) == len(STREAMS) - 1

        predicted_body = predicted_joints[..., :22, :]
        target_body = target_joints[..., :22, :]
        predicted_root = predicted_body[..., :1, :]
        target_root = target_body[..., :1, :]
        body_error = torch.linalg.vector_norm(
            (predicted_body - predicted_root) - (target_body - target_root),
            dim=-1,
        ).mean(dim=-1)
        body_error = body_error + torch.linalg.vector_norm(
            predicted_root.squeeze(-2) - target_root.squeeze(-2),
            dim=-1,
        )
        body_loss = self._task_frame_mean(
            body_error / self.config.body_completion_scale_m,
            valid_frames,
            completion & ~observed[:, STREAMS.index("body")],
        )

        hand_indices = torch.tensor(
            (28, 43),
            dtype=torch.long,
            device=predicted_joints.device,
        )
        hand_error = torch.linalg.vector_norm(
            predicted_joints.index_select(-2, hand_indices)
            - target_joints.index_select(-2, hand_indices),
            dim=-1,
        ).mean(dim=-1)
        hand_loss = self._task_frame_mean(
            hand_error / self.config.hand_completion_scale_m,
            valid_frames,
            completion & ~observed[:, STREAMS.index("hand")],
        )

        object_error = torch.linalg.vector_norm(
            predicted_object_points - target_object_points,
            dim=-1,
        ).mean(dim=-1)
        object_error = object_error + torch.linalg.vector_norm(
            predicted_translation - target_translation,
            dim=-1,
        )
        object_loss = self._task_frame_mean(
            object_error / self.config.object_completion_scale_m,
            valid_frames,
            completion & ~observed[:, STREAMS.index("object")],
        )
        return body_loss, hand_loss, object_loss

    @staticmethod
    def _task_frame_mean(
        values: torch.Tensor,
        valid_frames: torch.Tensor,
        selected_samples: torch.Tensor,
    ) -> torch.Tensor:
        weight = valid_frames & selected_samples.unsqueeze(1)
        if not bool(weight.any()):
            return values.new_zeros(())
        return (values * weight.to(dtype=values.dtype)).sum() / weight.sum()

    def _select_flow_samples(
        self,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        valid = (timestep >= self.config.flow_time_min) & (
            timestep <= self.config.flow_time_max
        )
        candidates = valid.nonzero(as_tuple=False).flatten()
        if candidates.numel() <= self.config.batch_size:
            return candidates
        order = torch.randperm(candidates.numel(), device=timestep.device)[
            : self.config.batch_size
        ]
        return candidates.index_select(0, order)

    def _motion_to_world(self, normalized_motion: torch.Tensor) -> torch.Tensor:
        mean = self.vae.motion_mean.view(1, 1, -1).to(normalized_motion)
        std = self.vae.motion_std.view(1, 1, -1).to(normalized_motion)
        return normalized_motion * std + mean

    @staticmethod
    def _split_motion(
        motion: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        joints = motion[..., :156].reshape(*motion.shape[:2], 52, 3)
        rotation = rotation_6d_to_matrix(motion[..., 186:192])
        translation = motion[..., 192:195]
        return joints, rotation, translation

    @staticmethod
    def _object_points_world(
        canonical_points: torch.Tensor,
        rotation: torch.Tensor,
        translation: torch.Tensor,
    ) -> torch.Tensor:
        return (
            torch.matmul(canonical_points[:, None], rotation.transpose(-1, -2))
            + translation[:, :, None]
        )

    def _choose_contact_aware_windows(
        self,
        target_motion: torch.Tensor,
        object_points: torch.Tensor,
        frame_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = target_motion.shape
        window_length = min(self.config.window_frames, sequence_length)
        indices = torch.empty(
            (batch_size, window_length), device=target_motion.device, dtype=torch.long
        )
        valid_frames = torch.zeros(
            (batch_size, window_length), device=target_motion.device, dtype=torch.bool
        )
        joints, rotation, translation = self._split_motion(target_motion)
        object_world = self._object_points_world(object_points, rotation, translation)

        for sample_index in range(batch_size):
            valid_length = int(frame_lengths[sample_index].item())
            valid_length = max(1, min(valid_length, sequence_length))
            contact_timeline = self._contact_timeline(
                joints[sample_index, :valid_length],
                object_world[sample_index, :valid_length],
            )
            start = self._sample_window_start(
                contact_timeline, valid_length, window_length
            )
            timeline = start + torch.arange(window_length, device=target_motion.device)
            indices[sample_index] = timeline.clamp_max(valid_length - 1)
            valid_frames[sample_index] = timeline < valid_length
        return indices, valid_frames

    def _contact_timeline(
        self, joints: torch.Tensor, object_points: torch.Tensor
    ) -> torch.Tensor:
        distances = torch.cdist(joints, object_points).amin(dim=-1)
        return (distances < self.config.contact_threshold_m).any(dim=-1)

    def _sample_window_start(
        self,
        contact: torch.Tensor,
        valid_length: int,
        window_length: int,
    ) -> int:
        max_start = max(valid_length - window_length, 0)
        if max_start == 0:
            return 0
        draw = torch.rand((), device=contact.device)
        all_starts = torch.arange(max_start + 1, device=contact.device)
        candidate_starts = all_starts
        if draw < 0.5:
            occupancy = torch.stack(
                [
                    contact[start : start + window_length].float().mean()
                    for start in candidate_starts
                ]
            )
            candidates = candidate_starts[occupancy >= 0.5]
            if candidates.numel() > 0:
                return int(
                    candidates[
                        torch.randint(candidates.numel(), (), device=contact.device)
                    ].item()
                )
        elif draw < 0.75 and valid_length > 1:
            change_points = (contact[1:] != contact[:-1]).nonzero(
                as_tuple=False
            ).flatten() + 1
            if change_points.numel() > 0:
                center = change_points[
                    torch.randint(change_points.numel(), (), device=contact.device)
                ]
                proposed = (center - window_length // 2).clamp(0, max_start)
                nearest = (candidate_starts - proposed).abs().argmin()
                return int(candidate_starts[nearest].item())
        return int(
            candidate_starts[
                torch.randint(candidate_starts.numel(), (), device=contact.device)
            ].item()
        )

    @staticmethod
    def _gather_windows(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        expanded = indices.unsqueeze(-1).expand(-1, -1, values.shape[-1])
        return values.gather(1, expanded)

    def _contact_weights(
        self,
        anchors: torch.Tensor,
        object_points: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> torch.Tensor:
        distance = torch.cdist(anchors, object_points).amin(dim=-1)
        weights = torch.sigmoid(
            (self.config.contact_threshold_m - distance)
            / self.config.contact_softness_m
        )
        return (weights * valid_frames.unsqueeze(-1)).detach()

    def _official_contact_losses(
        self,
        target_joints: torch.Tensor,
        target_object_points: torch.Tensor,
        predicted_joints: torch.Tensor,
        predicted_object_points: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        target_distance = (
            torch.cdist(target_joints, target_object_points).amin(dim=-1).detach()
        )
        predicted_distance = torch.cdist(
            predicted_joints, predicted_object_points
        ).amin(dim=-1)
        target_contact = (target_distance < self.config.contact_threshold_m).to(
            predicted_distance.dtype
        )
        logits = (
            self.config.contact_threshold_m - predicted_distance
        ) / self.config.contact_softness_m
        frame_mask = valid_frames.unsqueeze(-1).to(predicted_distance.dtype)
        positive_weight = logits.new_tensor(self.config.contact_positive_weight)
        bce_values = functional.binary_cross_entropy_with_logits(
            logits,
            target_contact,
            pos_weight=positive_weight,
            reduction="none",
        )
        bce = (bce_values * frame_mask).sum() / (
            frame_mask.sum().clamp_min(1.0) * target_contact.shape[-1]
        )

        probabilities = torch.sigmoid(logits) * frame_mask
        masked_target = target_contact * frame_mask
        intersection = (probabilities * masked_target).sum(dim=(1, 2))
        denominator = probabilities.sum(dim=(1, 2)) + masked_target.sum(dim=(1, 2))
        dice = (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()

        hard_prediction = (
            predicted_distance < self.config.contact_threshold_m
        ) & valid_frames.unsqueeze(-1)
        hard_target = target_contact.bool() & valid_frames.unsqueeze(-1)
        true_positive = (hard_prediction & hard_target).sum().float()
        false_positive = (hard_prediction & ~hard_target).sum().float()
        false_negative = (~hard_prediction & hard_target).sum().float()
        precision = true_positive / (true_positive + false_positive).clamp_min(1.0)
        recall = true_positive / (true_positive + false_negative).clamp_min(1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
        valid_count = (valid_frames.sum() * target_contact.shape[-1]).clamp_min(1)
        return (
            bce,
            dice,
            {
                "geometry_contact_precision": precision,
                "geometry_contact_recall": recall,
                "geometry_contact_f1": f1,
                "geometry_contact_gt_fraction": hard_target.sum().float() / valid_count,
                "geometry_contact_pred_fraction": hard_prediction.sum().float()
                / valid_count,
            },
        )

    @staticmethod
    def _object_local(
        points: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor
    ) -> torch.Tensor:
        return torch.matmul(points - translation.unsqueeze(-2), rotation)

    def _anchor_loss(
        self,
        predicted_anchors: torch.Tensor,
        target_anchors: torch.Tensor,
        predicted_rotation: torch.Tensor,
        predicted_translation: torch.Tensor,
        target_rotation: torch.Tensor,
        target_translation: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        predicted_local = self._object_local(
            predicted_anchors, predicted_rotation, predicted_translation
        )
        target_local = self._object_local(
            target_anchors, target_rotation, target_translation
        )
        error = functional.smooth_l1_loss(
            predicted_local / self.config.anchor_scale_m,
            target_local / self.config.anchor_scale_m,
            reduction="none",
        ).mean(dim=-1)
        return (error * weights).sum() / weights.sum().clamp_min(1.0)

    def _episode_loss(
        self,
        predicted_anchors: torch.Tensor,
        target_anchors: torch.Tensor,
        predicted_rotation: torch.Tensor,
        predicted_translation: torch.Tensor,
        target_rotation: torch.Tensor,
        target_translation: torch.Tensor,
        weights: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> torch.Tensor:
        predicted_local = self._object_local(
            predicted_anchors, predicted_rotation, predicted_translation
        )
        target_local = self._object_local(
            target_anchors, target_rotation, target_translation
        )
        losses = []
        for stride in self.config.episode_strides:
            if stride < 1 or predicted_anchors.shape[1] <= stride:
                continue
            predicted_delta = (
                predicted_local[:, stride:] - predicted_local[:, :-stride]
            ) / self.config.episode_scale_m
            target_delta = (
                target_local[:, stride:] - target_local[:, :-stride]
            ) / self.config.episode_scale_m
            error = functional.smooth_l1_loss(
                predicted_delta, target_delta, reduction="none"
            ).mean(dim=-1)
            pair_weights = (
                weights[:, stride:]
                * weights[:, :-stride]
                * (valid_frames[:, stride:] & valid_frames[:, :-stride]).unsqueeze(-1)
            )
            losses.append(
                (error * pair_weights).sum() / pair_weights.sum().clamp_min(1.0)
            )
        if not losses:
            return predicted_anchors.new_zeros(())
        return torch.stack(losses).mean()

    def _body_to_object_penetration(
        self,
        anchors: torch.Tensor,
        anchor_radii: torch.Tensor,
        rotation: torch.Tensor,
        translation: torch.Tensor,
        valid_frames: torch.Tensor,
        collections: Sequence[str],
        sequence_names: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        object_local_anchors = self._object_local(anchors, rotation, translation)
        sdf, valid_assets = self.sdf_cache.query_batch(
            object_local_anchors,
            collections,
            sequence_names,
            strict=self.config.require_sdf,
        )
        overlap = functional.relu(
            anchor_radii.view(1, 1, -1) - sdf - self.config.penetration_tolerance_m
        ).square()
        frame_weights = (
            valid_frames.unsqueeze(-1) * valid_assets.view(-1, 1, 1)
        ).float()
        denominator = frame_weights.sum().clamp_min(1.0) * overlap.shape[-1]
        return (
            overlap * frame_weights
        ).sum() / denominator, valid_assets.float().mean()

    def _object_to_body_penetration(
        self,
        object_points: torch.Tensor,
        joints: torch.Tensor,
        valid_frames: torch.Tensor,
    ) -> torch.Tensor:
        signed_distance = capsule_union_signed_distance(
            object_points, joints, self.proxy_radii
        )
        overlap = functional.relu(
            -signed_distance - self.config.penetration_tolerance_m
        ).square()
        topk_count = max(1, int(overlap.shape[-1] * self.config.object_topk_fraction))
        hard_overlap = overlap.topk(topk_count, dim=-1).values.mean(dim=-1)
        frame_weights = valid_frames.float()
        full_mean = (
            overlap.mean(dim=-1) * frame_weights
        ).sum() / frame_weights.sum().clamp_min(1.0)
        hard_mean = (
            hard_overlap * frame_weights
        ).sum() / frame_weights.sum().clamp_min(1.0)
        return full_mean + hard_mean

    def _loss_scales(self, global_step: int) -> tuple[float, float]:
        contact_warmup = max(
            1, round(self.config.contact_warmup_fraction * self.total_steps)
        )
        contact_scale = min(float(global_step + 1) / contact_warmup, 1.0)
        penetration_start = round(
            self.config.penetration_start_fraction * self.total_steps
        )
        penetration_ramp = max(
            1, round(self.config.penetration_ramp_fraction * self.total_steps)
        )
        penetration_scale = min(
            max(float(global_step + 1 - penetration_start) / penetration_ramp, 0.0), 1.0
        )
        return contact_scale, penetration_scale

    @staticmethod
    def _empty_metrics(zero: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "geometry": zero,
            "geometry_contact_bce": zero,
            "geometry_contact_dice": zero,
            "geometry_anchor": zero,
            "geometry_episode": zero,
            "geometry_body_to_object": zero,
            "geometry_object_to_body": zero,
            "geometry_body_completion": zero,
            "geometry_hand_completion": zero,
            "geometry_object_completion": zero,
            "geometry_contact_scale": zero,
            "geometry_penetration_scale": zero,
            "geometry_sdf_valid_fraction": zero,
            "geometry_contact_anchor_fraction": zero,
            "geometry_contact_precision": zero,
            "geometry_contact_recall": zero,
            "geometry_contact_f1": zero,
            "geometry_contact_gt_fraction": zero,
            "geometry_contact_pred_fraction": zero,
        }
