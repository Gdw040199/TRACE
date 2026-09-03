# Adapted from LIGHT's eval/eval_t2hoi.py and MotionHiFlow's conditional Euler sampling.
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from model.hoi_flow import HOIConditionEncoder, STREAMS
from model.hoi_flow.flow_matching import euler_sample_streams
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.layout import HOIStreamLayout
from model.latent_hoi.temporal import latent_lengths

from .light_fid import LIGHTReconstructionFID, _frechet_distance
from .light_protocol_metrics import (
    LIGHTJointSDFPenetration,
    light_contact_metrics,
    light_contact_region_metrics,
    light_diversity,
    light_foot_skating_ratio,
    transform_object_points,
)
from geometry import rotation_6d_to_matrix


LIGHT_LAYOUT = HOIStreamLayout()


class LatentSampler(Protocol):
    device: torch.device

    def sample(self, batch: Mapping[str, object], generator: torch.Generator) -> dict[str, torch.Tensor]: ...


class PredictionVideoRenderer(Protocol):
    def render_prediction(
        self,
        prediction: np.ndarray,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
        caption: str,
    ) -> Path: ...


class DirectCouplingGenerationSampler:
    def __init__(
        self,
        model: torch.nn.Module,
        condition_encoder: HOIConditionEncoder,
        device: torch.device,
        steps: int,
    ) -> None:
        self.model = model
        self.condition_encoder = condition_encoder
        self.device = device
        self.steps = steps

    @torch.no_grad()
    def sample(self, batch: Mapping[str, object], generator: torch.Generator) -> dict[str, torch.Tensor]:
        lengths, captions, obj_bps = _sampling_inputs(batch, self.device)
        maximum = int(lengths.max().item())
        initial = {
            name: torch.randn(
                (lengths.shape[0], int(self.model.latent_dims[name]), maximum),
                device=self.device,
                generator=generator,
            )
            for name in STREAMS
        }
        condition = self.condition_encoder(captions, obj_bps)
        return euler_sample_streams(
            lambda state, timestep: self.model(state, timestep, condition, lengths), initial, lengths, self.steps
        )


class FlowGenerationEvaluator:
    def __init__(
        self,
        light_evaluator: LIGHTReconstructionFID,
        vae: SplitTemporalVAE,
        normalizer: object,
        sampler: LatentSampler,
        device: torch.device,
        r_precision_batch_size: int = 256,
        protocol_frames: int = 300,
        contact_regions: bool = False,
    ) -> None:
        self.light_evaluator = light_evaluator
        self.vae = vae.to(device).eval()
        self.normalizer = normalizer
        self.sampler = sampler
        self.device = device
        self.r_precision_batch_size = r_precision_batch_size
        self.protocol_frames = protocol_frames
        self.contact_regions = contact_regions
        self.penetration = LIGHTJointSDFPenetration(light_evaluator.data_root, device)

    @torch.no_grad()
    def evaluate(self, loader: Iterable[Mapping[str, object]], seed: int) -> dict[str, float]:
        generator = _make_generator(self.device, seed)
        reference_embeddings: list[np.ndarray] = []
        prediction_embeddings: list[np.ndarray] = []
        text_embeddings: list[np.ndarray] = []
        protocol_sums: dict[str, float] = {}
        for batch in loader:
            target, prediction, lengths = self._generate(batch, generator)
            object_points = _required_tensor(batch, "object_points").to(self.device, non_blocking=True)
            collections = _required_string_list(batch, "collections")
            sequence_names = _required_string_list(batch, "sequence_names")
            captions = _required_string_list(batch, "captions")
            target_features = self.light_evaluator._features(target, object_points, collections, sequence_names)
            prediction_features = self.light_evaluator._features(prediction, object_points, collections, sequence_names)
            length_list = lengths.detach().cpu().tolist()
            reference_embeddings.append(self.light_evaluator.encoder(target_features, length_list).loc.cpu().numpy())
            motion_embedding = self.light_evaluator.encoder(prediction_features, length_list).loc.cpu().numpy()
            prediction_embeddings.append(motion_embedding)
            text_embedding = self.light_evaluator._get_text_encoder()(captions).loc.cpu().numpy()
            text_embeddings.append(text_embedding)
            local_protocol = _protocol_metrics(
                target,
                prediction,
                object_points,
                lengths,
                collections,
                sequence_names,
                self.penetration,
                self.protocol_frames,
                self.contact_regions,
            )
            for name, value in local_protocol.items():
                protocol_sums[name] = protocol_sums.get(name, 0.0) + value * len(captions)
        if not reference_embeddings:
            raise RuntimeError("Generation evaluation loader produced no sequences")
        reference = np.concatenate(reference_embeddings)
        prediction = np.concatenate(prediction_embeddings)
        text = np.concatenate(text_embeddings)
        r_precision = _grouped_r_precision(text, prediction, self.r_precision_batch_size)
        metrics = {
            "light_fid": _frechet_distance(reference, prediction),
            "light_r_precision_top1": float(r_precision[0]),
            "light_r_precision_top2": float(r_precision[1]),
            "light_r_precision_top3": float(r_precision[2]),
            "light_matching": float(np.linalg.norm(text - prediction, axis=1).mean()),
            "light_diversity_real": light_diversity(reference, 300 if len(reference) > 300 else 50, seed),
            "light_diversity_generation": light_diversity(
                prediction,
                300 if len(prediction) > 300 else 50,
                seed,
            ),
        }
        metrics.update({f"light_{name}": value / len(reference) for name, value in protocol_sums.items()})
        return metrics

    @torch.no_grad()
    def render_samples(
        self,
        loader: Iterable[Mapping[str, object]],
        renderer: PredictionVideoRenderer,
        output_dir: str | Path,
        count: int,
        max_frames: int,
        seed: int,
    ) -> list[Path]:
        if count < 1:
            return []
        generator = _make_generator(self.device, seed)
        output_dir = Path(output_dir)
        paths: list[Path] = []
        for batch in loader:
            _, prediction, lengths = self._generate(batch, generator)
            captions = _required_string_list(batch, "captions")
            collections = _required_string_list(batch, "collections")
            sequence_names = _required_string_list(batch, "sequence_names")
            for index in range(prediction.shape[0]):
                if len(paths) >= count:
                    return paths
                sequence_name = sequence_names[index]
                safe_name = "".join(character if character.isalnum() or character in "-_" else "_" for character in sequence_name)
                length = min(int(lengths[index].item()), max_frames)
                with torch.enable_grad():
                    paths.append(
                        renderer.render_prediction(
                            prediction[index, :length].detach().cpu().numpy(),
                            collections[index],
                            sequence_name,
                            output_dir / f"{len(paths):02d}_{safe_name}.mp4",
                            captions[index],
                        )
                    )
        return paths

    def _generate(
        self,
        batch: Mapping[str, object],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target = _required_tensor(batch, "motion").to(self.device, non_blocking=True)
        lengths = _required_tensor(batch, "lengths").to(self.device, non_blocking=True).long()
        sample_batch = dict(batch)
        sample_batch["latent_lengths"] = latent_lengths(lengths, self.vae.downsample_levels)
        normalized_latents = self.sampler.sample(sample_batch, generator)
        denormalize = getattr(self.normalizer, "denormalize", None)
        if not callable(denormalize):
            raise TypeError("Flow generation requires a stream latent normalizer with denormalize()")
        latents = denormalize(normalized_latents)
        normalized_prediction = self.vae.decode(latents, target.shape[1])
        prediction = normalized_prediction.float() * self.vae.motion_std.view(1, 1, -1) + self.vae.motion_mean.view(1, 1, -1)
        return target.float(), prediction, lengths


def _sampling_inputs(batch: Mapping[str, object], device: torch.device) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    lengths = _required_tensor(batch, "latent_lengths").to(device, non_blocking=True).long()
    captions = _required_string_list(batch, "captions")
    obj_bps = _required_tensor(batch, "obj_bps").to(device, non_blocking=True)
    return lengths, captions, obj_bps


def _required_tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Generation evaluation batch requires tensor {name}")
    return value


def _required_string_list(batch: Mapping[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise TypeError(f"Generation evaluation batch requires non-empty string list {name}")
    return [str(item) for item in value]


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _r_precision(text: np.ndarray, motion: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(text[:, None, :] - motion[None, :, :], axis=-1)
    rankings = np.argsort(distances, axis=1)
    correct = rankings == np.arange(len(text))[:, None]
    return _r_precision_top3(correct)


def _grouped_r_precision(text: np.ndarray, motion: np.ndarray, batch_size: int) -> np.ndarray:
    if batch_size < 3:
        raise ValueError("LIGHT R-Precision batch size must be at least three")
    total = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(text), batch_size):
        text_group = text[start : start + batch_size]
        motion_group = motion[start : start + batch_size]
        if len(text_group) < 3:
            continue
        total += _r_precision(text_group, motion_group)
        count += len(text_group)
    if count == 0:
        raise RuntimeError("LIGHT R-Precision requires at least three generated test sequences")
    return total / count


def _r_precision_top3(correct: np.ndarray) -> np.ndarray:
    cumulative = np.logical_or.accumulate(correct[:, :3], axis=1)
    return cumulative.sum(axis=0, dtype=np.float64)


def _protocol_metrics(
    target: torch.Tensor,
    prediction: torch.Tensor,
    object_points: torch.Tensor,
    lengths: torch.Tensor,
    collections: list[str],
    sequence_names: list[str],
    penetration: LIGHTJointSDFPenetration,
    protocol_frames: int,
    contact_regions: bool = False,
) -> dict[str, float]:
    target_rotation = rotation_6d_to_matrix(target[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end])
    prediction_rotation = rotation_6d_to_matrix(
        prediction[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
    )
    target_translation = target[..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end]
    prediction_translation = prediction[..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end]
    target_joints = target[..., :156].reshape(target.shape[0], target.shape[1], 52, 3)
    prediction_joints = prediction[..., :156].reshape(prediction.shape[0], prediction.shape[1], 52, 3)
    target_object_points = transform_object_points(object_points, target_rotation, target_translation)
    prediction_object_points = transform_object_points(object_points, prediction_rotation, prediction_translation)
    metrics = light_contact_metrics(
        target_joints,
        target_object_points,
        prediction_joints,
        prediction_object_points,
        lengths,
    )
    if contact_regions:
        metrics.update(
            light_contact_region_metrics(
                target_joints,
                target_object_points,
                prediction_joints,
                prediction_object_points,
                lengths,
            )
        )
    metrics["foot_skating_real"] = light_foot_skating_ratio(target_joints, lengths, protocol_frames)
    metrics["foot_skating_generation"] = light_foot_skating_ratio(
        prediction_joints,
        lengths,
        protocol_frames,
    )
    metrics["joint_sdf_penetration_real_m"] = penetration.evaluate(
        target_joints,
        target_rotation,
        target_translation,
        lengths,
        collections,
        sequence_names,
    )
    metrics["joint_sdf_penetration_generation_m"] = penetration.evaluate(
        prediction_joints,
        prediction_rotation,
        prediction_translation,
        lengths,
        collections,
        sequence_names,
    )
    return metrics
