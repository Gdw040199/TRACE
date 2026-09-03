# Evaluates clamped multimodal flow paths with OMOMO/Uni-HOI-aligned metrics.
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from evaluation.light_protocol_metrics import (
    LIGHTJointSDFPenetration,
    light_foot_skating_ratio,
    transform_object_points,
)
from geometry import rotation_6d_to_matrix
from model.hoi_flow import (
    ANY_STREAM_TASKS,
    FlowCondition,
    HOIConditionEncoder,
    STREAMS,
    AnyStreamTask,
    observation_mask_for_task,
)
from model.hoi_flow.flow_matching import euler_sample_streams
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.layout import HOIStreamLayout
from model.latent_hoi.temporal import latent_lengths
from train.online_latents import StreamLatentNormalizer


LIGHT_LAYOUT = HOIStreamLayout()
OMOMO_HAND_JOINT_INDICES = (28, 43)
OMOMO_CONTACT_THRESHOLD_M = 0.05


class ConditionalVideoRenderer(Protocol):
    def render_prediction(
        self,
        prediction: np.ndarray,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
        caption: str,
    ) -> Path:
        ...


@dataclass(frozen=True)
class AnyStreamGenerationResult:
    target: torch.Tensor
    prediction: torch.Tensor
    task: AnyStreamTask


@dataclass(frozen=True)
class AnyStreamPreparedBatch:
    target: torch.Tensor
    frame_lengths: torch.Tensor
    stream_lengths: torch.Tensor
    endpoints: dict[str, torch.Tensor]
    condition: FlowCondition


class AnyStreamGenerationSampler:
    def __init__(
        self,
        model: torch.nn.Module,
        condition_encoder: HOIConditionEncoder,
        vae: SplitTemporalVAE,
        normalizer: StreamLatentNormalizer,
        device: torch.device,
        steps: int,
    ) -> None:
        if steps < 1:
            raise ValueError("Any-Stream sampling requires at least one flow step")
        if not bool(getattr(model, "any_stream_conditioning", False)):
            raise ValueError("Any-Stream sampling requires an Any-Stream flow model")
        self.model = model.to(device).eval()
        self.condition_encoder = condition_encoder.to(device).eval()
        self.vae = vae.to(device).eval()
        self.normalizer = normalizer
        self.device = device
        self.steps = int(steps)

    @torch.no_grad()
    def generate(
        self,
        batch: Mapping[str, object],
        task_name: str,
        generator: torch.Generator,
    ) -> AnyStreamGenerationResult:
        prepared = self.prepare(batch)
        return self.generate_prepared(prepared, task_name, generator)

    @torch.no_grad()
    def prepare(
        self,
        batch: Mapping[str, object],
    ) -> AnyStreamPreparedBatch:
        target = (
            _required_tensor(batch, "motion").to(self.device, non_blocking=True).float()
        )
        frame_lengths = (
            _required_tensor(batch, "lengths").to(self.device, non_blocking=True).long()
        )
        captions = _required_string_list(batch, "captions")
        obj_bps = _required_tensor(batch, "obj_bps").to(self.device, non_blocking=True)
        stream_lengths = latent_lengths(frame_lengths, self.vae.downsample_levels)
        normalized_target = (
            target - self.vae.motion_mean.view(1, 1, -1)
        ) / self.vae.motion_std.view(1, 1, -1)
        encoded = self.vae.encode(normalized_target, sample_posterior=False)
        endpoints = self.normalizer.normalize(
            {name: encoded[name]["mean"] for name in STREAMS}
        )
        condition = self.condition_encoder(captions, obj_bps)
        return AnyStreamPreparedBatch(
            target=target,
            frame_lengths=frame_lengths,
            stream_lengths=stream_lengths,
            endpoints=endpoints,
            condition=condition,
        )

    @torch.no_grad()
    def generate_prepared(
        self,
        prepared: AnyStreamPreparedBatch,
        task_name: str,
        generator: torch.Generator,
    ) -> AnyStreamGenerationResult:
        task = _task(task_name)
        batch_size = prepared.target.shape[0]
        maximum = int(prepared.stream_lengths.max().item())
        initial: dict[str, torch.Tensor] = {}
        for name in STREAMS:
            if name in task.observed_streams:
                initial[name] = prepared.endpoints[name].clone()
            else:
                initial[name] = torch.randn(
                    (batch_size, int(self.model.latent_dims[name]), maximum),
                    device=self.device,
                    dtype=prepared.endpoints[name].dtype,
                    generator=generator,
                )
        observation_mask = observation_mask_for_task(
            task.name,
            batch_size,
            self.device,
        )
        sampled = euler_sample_streams(
            lambda state, timestep: self.model(
                state,
                timestep,
                prepared.condition,
                prepared.stream_lengths,
                observation_mask=observation_mask,
            ),
            initial,
            prepared.stream_lengths,
            self.steps,
            observed_endpoints=prepared.endpoints,
            observation_mask=observation_mask,
        )
        denormalized = self.normalizer.denormalize(sampled)
        decoded = self.vae.decode(denormalized, prepared.target.shape[1])
        prediction = decoded.float() * self.vae.motion_std.view(
            1, 1, -1
        ) + self.vae.motion_mean.view(1, 1, -1)
        prediction = prediction.clone()
        for name in task.observed_streams:
            stream_slice = stream_feature_slice(name)
            prediction[..., stream_slice] = prepared.target[..., stream_slice]
        return AnyStreamGenerationResult(prepared.target, prediction, task)


class AnyStreamConditionalEvaluator:
    def __init__(
        self,
        sampler: AnyStreamGenerationSampler,
        device: torch.device,
        penetration: LIGHTJointSDFPenetration | None = None,
        protocol_frames: int = 300,
    ) -> None:
        self.sampler = sampler
        self.device = device
        self.penetration = penetration
        self.protocol_frames = int(protocol_frames)

    @torch.no_grad()
    def evaluate(
        self,
        loader: Iterable[Mapping[str, object]],
        task_name: str,
        seed: int,
    ) -> dict[str, float]:
        return self.evaluate_many(loader, (task_name,), seed)[task_name]

    @torch.no_grad()
    def evaluate_many(
        self,
        loader: Iterable[Mapping[str, object]],
        task_names: Sequence[str],
        seed: int,
    ) -> dict[str, dict[str, float]]:
        tasks = tuple(_task(name) for name in task_names)
        if not tasks or any(not task.observed_streams for task in tasks):
            raise ValueError("Conditional evaluation requires observed-stream tasks")
        if len({task.name for task in tasks}) != len(tasks):
            raise ValueError("Conditional evaluation tasks must be unique")
        generators = {
            task.name: torch.Generator(device=self.device).manual_seed(
                int(seed) + ANY_STREAM_TASKS.index(task)
            )
            for task in tasks
        }
        sums: dict[str, dict[str, float]] = {task.name: {} for task in tasks}
        sample_count = 0
        for batch in loader:
            prepared = self.sampler.prepare(batch)
            object_points = (
                _required_tensor(batch, "object_points")
                .to(self.device, non_blocking=True)
                .float()
            )
            collections = _required_string_list(batch, "collections")
            sequence_names = _required_string_list(batch, "sequence_names")
            for task in tasks:
                result = self.sampler.generate_prepared(
                    prepared,
                    task.name,
                    generators[task.name],
                )
                metrics = any_stream_paired_metrics(
                    result.target,
                    result.prediction,
                    object_points,
                    prepared.frame_lengths,
                    task,
                )
                if self.penetration is not None:
                    metrics.update(
                        any_stream_physical_metrics(
                            result.target,
                            result.prediction,
                            prepared.frame_lengths,
                            task,
                            self.penetration,
                            self.protocol_frames,
                            collections,
                            sequence_names,
                        )
                    )
                for name, value in metrics.items():
                    sums[task.name][name] = (
                        sums[task.name].get(name, 0.0)
                        + float(value) * prepared.target.shape[0]
                    )
            batch_size = prepared.target.shape[0]
            sample_count += batch_size
        if sample_count == 0:
            raise RuntimeError("Any-Stream evaluation loader produced no sequences")
        return {
            task.name: {
                name: value / sample_count for name, value in sums[task.name].items()
            }
            for task in tasks
        }

    @torch.no_grad()
    def render_samples(
        self,
        loader: Iterable[Mapping[str, object]],
        task_name: str,
        renderer: ConditionalVideoRenderer,
        output_dir: str | Path,
        count: int,
        max_frames: int,
        seed: int,
    ) -> list[Path]:
        if count < 1:
            return []
        task = _task(task_name)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        output_dir = Path(output_dir)
        paths: list[Path] = []
        for batch in loader:
            prepared = self.sampler.prepare(batch)
            result = self.sampler.generate_prepared(prepared, task.name, generator)
            lengths = _required_tensor(batch, "lengths")
            captions = _required_string_list(batch, "captions")
            collections = _required_string_list(batch, "collections")
            sequence_names = _required_string_list(batch, "sequence_names")
            for index in range(result.prediction.shape[0]):
                if len(paths) >= count:
                    return paths
                length = min(int(lengths[index].item()), int(max_frames))
                safe_name = _safe_filename(sequence_names[index])
                condition = ", ".join(task.observed_streams)
                caption = f"{captions[index]} | given: {condition}"
                with torch.enable_grad():
                    paths.append(
                        renderer.render_prediction(
                            result.prediction[index, :length].detach().cpu().numpy(),
                            collections[index],
                            sequence_names[index],
                            output_dir / f"{len(paths):02d}_{safe_name}.mp4",
                            caption,
                        )
                    )
        return paths


class AnyStreamPeriodicEvaluator:
    def __init__(
        self, full_evaluator: object, conditional: AnyStreamConditionalEvaluator
    ) -> None:
        self.full_evaluator = full_evaluator
        self.conditional = conditional

    def evaluate(
        self,
        loader: Iterable[Mapping[str, object]],
        seed: int,
    ) -> dict[str, float]:
        evaluate_full = getattr(self.full_evaluator, "evaluate", None)
        if not callable(evaluate_full):
            raise TypeError("Any-Stream periodic validation requires a full evaluator")
        metrics = dict(evaluate_full(loader, seed))
        conditional_results = self.conditional.evaluate_many(
            loader,
            tuple(task.name for task in ANY_STREAM_TASKS[1:]),
            seed,
        )
        for task in ANY_STREAM_TASKS[1:]:
            metrics.update(
                {
                    f"any_stream_{task.name}_{name}": value
                    for name, value in conditional_results[task.name].items()
                }
            )
        return metrics

    def render_samples(
        self,
        loader: Iterable[Mapping[str, object]],
        renderer: object,
        output_dir: str | Path,
        count: int,
        max_frames: int,
        seed: int,
    ) -> list[Path]:
        render_full = getattr(self.full_evaluator, "render_samples", None)
        if not callable(render_full):
            raise TypeError("Any-Stream periodic validation requires full rendering")
        return render_full(loader, renderer, output_dir, count, max_frames, seed)


def any_stream_paired_metrics(
    target: torch.Tensor,
    prediction: torch.Tensor,
    object_points: torch.Tensor,
    lengths: torch.Tensor,
    task: AnyStreamTask,
) -> dict[str, float]:
    if target.shape != prediction.shape or target.shape[-1] != LIGHT_LAYOUT.motion_dim:
        raise ValueError(
            "Any-Stream paired metrics require matching [batch, time, 195] motion"
        )
    generated = set(task.generated_streams)
    metrics: dict[str, float] = {}
    target_joints = target[..., :156].reshape(*target.shape[:2], 52, 3)
    prediction_joints = prediction[..., :156].reshape(*prediction.shape[:2], 52, 3)

    if "body" in generated:
        target_body = target_joints[..., :22, :]
        prediction_body = prediction_joints[..., :22, :]
        target_root = target_body[..., :1, :]
        prediction_root = prediction_body[..., :1, :]
        root_relative_error = torch.linalg.vector_norm(
            (prediction_body - prediction_root) - (target_body - target_root),
            dim=-1,
        ).mean(dim=-1)
        root_translation_error = torch.linalg.vector_norm(
            prediction_root.squeeze(-2) - target_root.squeeze(-2),
            dim=-1,
        )
        metrics["body_root_relative_mpjpe_mm"] = _sequence_mean(
            root_relative_error,
            lengths,
        ) * 1000.0
        metrics["root_translation_error_mm"] = _sequence_mean(
            root_translation_error,
            lengths,
        ) * 1000.0

    if "hand" in generated:
        hand_indices = torch.as_tensor(
            OMOMO_HAND_JOINT_INDICES,
            device=target.device,
            dtype=torch.long,
        )
        hand_error = torch.linalg.vector_norm(
            prediction_joints.index_select(-2, hand_indices)
            - target_joints.index_select(-2, hand_indices),
            dim=-1,
        ).mean(dim=-1)
        metrics["hand_jpe_mm"] = _sequence_mean(hand_error, lengths) * 1000.0

    target_rotation = rotation_6d_to_matrix(
        target[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
    )
    prediction_rotation = rotation_6d_to_matrix(
        prediction[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
    )
    target_translation = target[
        ..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
    ]
    prediction_translation = prediction[
        ..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
    ]
    target_object = transform_object_points(
        object_points,
        target_rotation,
        target_translation,
    )
    prediction_object = transform_object_points(
        object_points,
        prediction_rotation,
        prediction_translation,
    )

    if "object" in generated:
        center_error = torch.linalg.vector_norm(
            prediction_translation - target_translation,
            dim=-1,
        )
        surface_error = torch.linalg.vector_norm(
            prediction_object - target_object,
            dim=-1,
        ).mean(dim=-1)
        metrics["object_center_error_m"] = _sequence_mean(center_error, lengths)
        metrics["object_v2v_error_m"] = _sequence_mean(surface_error, lengths)

    # OMOMO and Uni-HOI define interaction at the frame level using two hand
    # anchors and an either-hand contact event. It is informative only when the
    # hand or object stream is generated. When both are observed (H+O->B), the
    # score would be a copied-condition invariant and is intentionally omitted.
    if generated.intersection({"hand", "object"}):
        metrics.update(
            omomo_hand_contact_metrics(
                target_joints,
                target_object,
                prediction_joints,
                prediction_object,
                lengths,
            )
        )

    metrics["observed_max_abs_error"] = observed_max_abs_error(
        target,
        prediction,
        task.observed_streams,
    )
    return metrics


def any_stream_physical_metrics(
    target: torch.Tensor,
    prediction: torch.Tensor,
    lengths: torch.Tensor,
    task: AnyStreamTask,
    penetration: LIGHTJointSDFPenetration,
    protocol_frames: int,
    collections: list[str],
    sequence_names: list[str],
) -> dict[str, float]:
    target_joints = target[..., :156].reshape(*target.shape[:2], 52, 3)
    prediction_joints = prediction[..., :156].reshape(*prediction.shape[:2], 52, 3)
    metrics: dict[str, float] = {}
    if "body" in task.generated_streams:
        metrics["foot_skating_ratio_real"] = light_foot_skating_ratio(
            target_joints,
            lengths,
            protocol_frames,
        )
        metrics["foot_skating_ratio_generation"] = light_foot_skating_ratio(
            prediction_joints,
            lengths,
            protocol_frames,
        )
    target_rotation = rotation_6d_to_matrix(
        target[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
    )
    prediction_rotation = rotation_6d_to_matrix(
        prediction[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
    )
    target_translation = target[
        ..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
    ]
    prediction_translation = prediction[
        ..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
    ]
    generated = set(task.generated_streams)
    if "object" in generated:
        joint_indices = tuple(range(52))
    elif generated == {"hand"}:
        joint_indices = tuple(range(22, 52))
    elif generated == {"body"}:
        joint_indices = tuple(range(22))
    else:
        joint_indices = tuple(
            index
            for name, indices in (
                ("body", range(22)),
                ("hand", range(22, 52)),
            )
            if name in generated
            for index in indices
        )
    selected = torch.as_tensor(joint_indices, device=target.device, dtype=torch.long)
    target_interaction_joints = target_joints.index_select(-2, selected)
    prediction_interaction_joints = prediction_joints.index_select(-2, selected)
    metrics["generated_interaction_sdf_penetration_real_m"] = penetration.evaluate(
        target_interaction_joints,
        target_rotation,
        target_translation,
        lengths,
        collections,
        sequence_names,
    )
    metrics["generated_interaction_sdf_penetration_generation_m"] = penetration.evaluate(
        prediction_interaction_joints,
        prediction_rotation,
        prediction_translation,
        lengths,
        collections,
        sequence_names,
    )
    return metrics


def omomo_hand_contact_metrics(
    target_joints: torch.Tensor,
    target_object_points: torch.Tensor,
    prediction_joints: torch.Tensor,
    prediction_object_points: torch.Tensor,
    lengths: torch.Tensor,
    threshold_m: float = OMOMO_CONTACT_THRESHOLD_M,
) -> dict[str, float]:
    """Frame-level either-hand contact metrics used by OMOMO and Uni-HOI."""
    if threshold_m <= 0.0:
        raise ValueError("OMOMO contact threshold must be positive")
    hand_indices = torch.as_tensor(
        OMOMO_HAND_JOINT_INDICES,
        device=target_joints.device,
        dtype=torch.long,
    )
    target_hands = target_joints.index_select(-2, hand_indices)
    prediction_hands = prediction_joints.index_select(-2, hand_indices)
    values: list[dict[str, float]] = []
    for index, raw_length in enumerate(lengths.detach().cpu().tolist()):
        length = min(max(int(raw_length), 1), target_joints.shape[1])
        target_distance = torch.cdist(
            target_hands[index, :length],
            target_object_points[index, :length],
        ).amin(dim=(-1, -2))
        prediction_distance = torch.cdist(
            prediction_hands[index, :length],
            prediction_object_points[index, :length],
        ).amin(dim=(-1, -2))
        target_contact = target_distance < threshold_m
        prediction_contact = prediction_distance < threshold_m
        true_positive = int((target_contact & prediction_contact).sum().item())
        false_positive = int(((~target_contact) & prediction_contact).sum().item())
        false_negative = int((target_contact & (~prediction_contact)).sum().item())
        true_negative = int(((~target_contact) & (~prediction_contact)).sum().item())
        precision = _zero_safe_ratio(true_positive, true_positive + false_positive)
        recall = _zero_safe_ratio(true_positive, true_positive + false_negative)
        accuracy = _zero_safe_ratio(
            true_positive + true_negative,
            true_positive + true_negative + false_positive + false_negative,
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0.0
            else 0.0
        )
        values.append(
            {
                "contact_precision": precision,
                "contact_recall": recall,
                "contact_accuracy": accuracy,
                "contact_f1": f1,
                "contact_percent": float(prediction_contact.float().mean().item()),
            }
        )
    return {
        name: float(np.mean([value[name] for value in values]))
        for name in values[0]
    }


def _sequence_mean(values: torch.Tensor, lengths: torch.Tensor) -> float:
    if values.ndim != 2 or values.shape[0] != lengths.shape[0]:
        raise ValueError("Sequence metric values must have shape [batch, time]")
    means = []
    for index, raw_length in enumerate(lengths.detach().cpu().tolist()):
        length = min(max(int(raw_length), 1), values.shape[1])
        means.append(values[index, :length].mean())
    return float(torch.stack(means).mean().detach().cpu())


def _zero_safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def observed_max_abs_error(
    target: torch.Tensor,
    prediction: torch.Tensor,
    observed_streams: tuple[str, ...],
) -> float:
    if not observed_streams:
        return 0.0
    errors = [
        (
            prediction[..., stream_feature_slice(name)]
            - target[..., stream_feature_slice(name)]
        )
        .abs()
        .max()
        for name in observed_streams
    ]
    return float(torch.stack(errors).max().detach().cpu())


def stream_feature_slice(name: str) -> slice:
    if name == "body":
        return slice(0, LIGHT_LAYOUT.body_end)
    if name == "hand":
        return slice(LIGHT_LAYOUT.body_end, LIGHT_LAYOUT.object_start)
    if name == "object":
        return slice(LIGHT_LAYOUT.object_start, LIGHT_LAYOUT.object_end)
    raise KeyError(f"Unknown HOI stream: {name}")


def _task(name: str) -> AnyStreamTask:
    for task in ANY_STREAM_TASKS:
        if task.name == name:
            return task
    raise ValueError(f"Unsupported Any-Stream task: {name}")


def _required_tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Any-Stream batch requires tensor {name}")
    return value


def _required_string_list(batch: Mapping[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise TypeError(f"Any-Stream batch requires non-empty string list {name}")
    return [str(item) for item in value]


def _safe_filename(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    )
