# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/eval/eval_t2hoi.py
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from geometry import rotation_6d_to_matrix
from model.latent_hoi.layout import HOIStreamLayout

from .light_motion_encoder import LIGHTMotionEncoder
from .light_protocol_metrics import (
    LIGHTJointSDFPenetration,
    light_contact_metrics,
    light_diversity,
    light_foot_skating_ratio,
    light_matching_score,
    transform_object_points,
)


LIGHT_LAYOUT = HOIStreamLayout()


class _TMACheckpointPlaceholder:
    def __new__(cls, *args: object, **kwargs: object) -> "_TMACheckpointPlaceholder":
        return super().__new__(cls)

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __setstate__(self, state: object) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _TMACheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if module == "tma" or module.startswith("tma."):
            return _TMACheckpointPlaceholder
        return super().find_class(module, name)


class _TMACheckpointPickle:
    Unpickler = _TMACheckpointUnpickler
    load = staticmethod(pickle.load)
    dump = staticmethod(pickle.dump)


def _load_evaluator_checkpoint(checkpoint_path: Path) -> Mapping[str, object]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as error:
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", pickle_module=_TMACheckpointPickle)
        except ModuleNotFoundError as fallback_error:
            raise RuntimeError(
                "The evaluator checkpoint contains unsupported metadata beyond tma.*; "
                "please use the official LIGHT evaluator.ckpt."
            ) from fallback_error
        except Exception as fallback_error:
            raise RuntimeError("Could not load the official LIGHT evaluator checkpoint") from fallback_error
        del error
    if not isinstance(checkpoint, Mapping):
        raise TypeError("The evaluator checkpoint must deserialize to a mapping")
    return checkpoint


def _matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def _frechet_distance(reference: np.ndarray, prediction: np.ndarray) -> float:
    if len(reference) < 2 or len(prediction) < 2:
        raise ValueError("LIGHT FID requires at least two validation sequences")
    try:
        from scipy import linalg
    except ImportError as error:
        raise RuntimeError("LIGHT FID requires scipy; install requirements.txt") from error
    reference_mean, prediction_mean = reference.mean(axis=0), prediction.mean(axis=0)
    reference_covariance = np.cov(reference, rowvar=False)
    prediction_covariance = np.cov(prediction, rowvar=False)
    covariance_root, _ = linalg.sqrtm(reference_covariance @ prediction_covariance, disp=False)
    if not np.isfinite(covariance_root).all():
        offset = np.eye(reference_covariance.shape[0]) * 1e-6
        covariance_root, _ = linalg.sqrtm((reference_covariance + offset) @ (prediction_covariance + offset), disp=False)
    if np.iscomplexobj(covariance_root):
        covariance_root = covariance_root.real
    mean_delta = reference_mean - prediction_mean
    return float(mean_delta @ mean_delta + np.trace(reference_covariance + prediction_covariance - 2.0 * covariance_root))


class LIGHTReconstructionFID:
    def __init__(
        self,
        checkpoint_path: str | Path,
        data_root: str | Path,
        device: torch.device,
        text_model_path: str | Path = "./models/distilbert-base-uncased",
    ) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"LIGHT evaluator checkpoint not found: {checkpoint_path}")
        try:
            from bps_torch.bps import bps_torch
        except ImportError as error:
            raise RuntimeError("LIGHT FID requires bps-torch; install requirements.txt") from error
        basis_path = Path(data_root) / "stats" / "bps_basis_set_128_1.npy"
        if not basis_path.exists():
            raise FileNotFoundError(f"LIGHT BPS basis is missing: {basis_path}")
        checkpoint = _load_evaluator_checkpoint(checkpoint_path)
        state_dict = checkpoint.get("state_dict", checkpoint)
        motion_state = {
            key.removeprefix("motionencoder."): value
            for key, value in state_dict.items()
            if key.startswith("motionencoder.")
        }
        if not motion_state:
            raise KeyError("The evaluator checkpoint has no motionencoder.* weights")
        self.text_state = {
            key.removeprefix("textencoder."): value
            for key, value in state_dict.items()
            if key.startswith("textencoder.")
        }
        self.device = device
        self.data_root = Path(data_root)
        self.text_model_path = str(text_model_path)
        self.encoder = LIGHTMotionEncoder().to(device)
        self.encoder.load_state_dict(motion_state, strict=True)
        self.encoder.eval()
        self.text_encoder: torch.nn.Module | None = None
        self.bps = bps_torch()
        self.basis = torch.from_numpy(np.load(basis_path).astype(np.float32)).to(device)

    def _get_text_encoder(self) -> torch.nn.Module:
        if not self.text_state:
            raise KeyError("The official LIGHT evaluator checkpoint has no textencoder.* weights")
        if self.text_encoder is None:
            from .light_text_encoder import LIGHTTextEncoder

            self.text_encoder = LIGHTTextEncoder(self.text_model_path).to(self.device)
            self.text_encoder.load_state_dict(self.text_state, strict=True)
            self.text_encoder.eval()
        return self.text_encoder

    def _canonical_rotation(self, rotation: torch.Tensor, collections: Sequence[str], sequence_names: Sequence[str]) -> torch.Tensor:
        canonical = rotation.clone()
        for index, (collection, sequence_name) in enumerate(zip(collections, sequence_names)):
            if "_" not in sequence_name:
                raise ValueError(f"Cannot infer the object name from sequence: {sequence_name}")
            dataset_name = collection.split("_")[0]
            object_name = sequence_name.rsplit("_", 1)[1]
            rotation_path = self.data_root / dataset_name / "objects" / object_name / f"{object_name}_can.npy"
            if not rotation_path.exists():
                raise FileNotFoundError(f"LIGHT canonical object rotation is missing: {rotation_path}")
            object_rotation = torch.from_numpy(np.load(rotation_path).astype(np.float32)).to(self.device)
            canonical[index] = rotation[index] @ object_rotation.transpose(-1, -2)
        return canonical

    def _features(
        self,
        motion: torch.Tensor,
        object_points: torch.Tensor,
        collections: Sequence[str],
        sequence_names: Sequence[str],
    ) -> torch.Tensor:
        rotations = rotation_6d_to_matrix(motion[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end])
        translations = motion[..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end]
        canonical_rotation = self._canonical_rotation(rotations, collections, sequence_names)
        return self._features_with_canonical_rotation(
            motion, object_points, rotations, translations, canonical_rotation
        )

    def features_external(
        self,
        motion: torch.Tensor,
        object_points: torch.Tensor,
    ) -> torch.Tensor:
        """Build auxiliary LIGHT features for an already canonicalized external mesh."""
        rotations = rotation_6d_to_matrix(
            motion[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
        )
        translations = motion[
            ..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
        ]
        return self._features_with_canonical_rotation(
            motion, object_points, rotations, translations, rotations
        )

    def _features_with_canonical_rotation(
        self,
        motion: torch.Tensor,
        object_points: torch.Tensor,
        rotations: torch.Tensor,
        translations: torch.Tensor,
        canonical_rotation: torch.Tensor,
    ) -> torch.Tensor:
        canonical = _matrix_to_rotation_6d(canonical_rotation)
        transformed_points = torch.matmul(object_points[:, None], rotations.transpose(-1, -2)) + translations[:, :, None]
        translated_basis = self.basis.view(1, 1, -1, 3) + translations[:, :, None]
        bps_features = self.bps.encode(
            x=transformed_points.flatten(0, 1),
            feature_type=["deltas"],
            custom_basis=translated_basis.flatten(0, 1),
        )["deltas"].reshape(motion.shape[0], motion.shape[1], -1)
        return torch.cat((motion[..., :156], canonical, translations, bps_features), dim=-1)

    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        loader: Iterable[Mapping[str, object]],
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> float:
        return self.evaluate_all(
            model, loader, mean, std, include_matching=False, include_penetration=False, include_protocol=False
        )["light_fid"]

    @torch.no_grad()
    def evaluate_all(
        self,
        model: torch.nn.Module,
        loader: Iterable[Mapping[str, object]],
        mean: torch.Tensor,
        std: torch.Tensor,
        include_matching: bool = True,
        include_penetration: bool = True,
        include_protocol: bool = True,
    ) -> dict[str, float]:
        reference_embeddings: list[np.ndarray] = []
        prediction_embeddings: list[np.ndarray] = []
        text_embeddings: list[np.ndarray] = []
        batch_metrics: dict[str, float] = {}
        sample_count = 0
        penetration = LIGHTJointSDFPenetration(self.data_root, self.device) if include_penetration else None
        for batch in loader:
            motion, lengths = batch["motion"], batch["lengths"]
            object_points = batch.get("object_points")
            if not isinstance(motion, torch.Tensor) or not isinstance(lengths, torch.Tensor):
                raise TypeError("LIGHT FID batch must contain motion and lengths tensors")
            if not isinstance(object_points, torch.Tensor):
                raise KeyError("LIGHT FID requires obj_points in each data.npz archive")
            collections = batch["collections"]
            sequence_names = batch["sequence_names"]
            if not isinstance(collections, list) or not isinstance(sequence_names, list):
                raise TypeError("LIGHT FID batch must include collection and sequence names")
            captions = batch.get("captions")
            if include_matching and (not isinstance(captions, list) or not all(isinstance(caption, str) for caption in captions)):
                raise KeyError("LIGHT Matching Score requires the original text captions in each data.npz archive")
            motion = motion.to(self.device, non_blocking=True)
            lengths = lengths.to(self.device, non_blocking=True)
            with torch.autocast(device_type=self.device.type, enabled=False):
                output = model(motion, lengths, sample_posterior=False)
            target = output["target"].float() * std.view(1, 1, -1) + mean.view(1, 1, -1)
            reconstruction = output["reconstruction"].float() * std.view(1, 1, -1) + mean.view(1, 1, -1)
            feature_target = self._features(
                target, object_points.to(self.device, non_blocking=True), collections, sequence_names
            )
            feature_reconstruction = self._features(
                reconstruction, object_points.to(self.device, non_blocking=True), collections, sequence_names
            )
            length_list = lengths.detach().cpu().tolist()
            reference_embeddings.append(self.encoder(feature_target, length_list).loc.cpu().numpy())
            prediction_embeddings.append(self.encoder(feature_reconstruction, length_list).loc.cpu().numpy())
            if include_matching:
                text_embeddings.append(self._get_text_encoder()(captions).loc.cpu().numpy())

            batch_size = target.shape[0]
            if include_protocol:
                target_joints = target[..., :156].reshape(target.shape[0], target.shape[1], 52, 3)
                reconstruction_joints = reconstruction[..., :156].reshape(reconstruction.shape[0], reconstruction.shape[1], 52, 3)
                target_rotation = rotation_6d_to_matrix(target[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end])
                reconstruction_rotation = rotation_6d_to_matrix(
                    reconstruction[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]
                )
                target_translation = target[..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end]
                reconstruction_translation = reconstruction[..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end]
                object_points = object_points.to(self.device, non_blocking=True)
                target_object = transform_object_points(object_points, target_rotation, target_translation)
                reconstruction_object = transform_object_points(object_points, reconstruction_rotation, reconstruction_translation)
                local_metrics = light_contact_metrics(
                    target_joints, target_object, reconstruction_joints, reconstruction_object, lengths
                )
                local_metrics["foot_skating_real"] = light_foot_skating_ratio(target_joints, lengths)
                local_metrics["foot_skating_reconstruction"] = light_foot_skating_ratio(reconstruction_joints, lengths)
                if penetration is not None:
                    local_metrics["joint_sdf_penetration_real_m"] = penetration.evaluate(
                        target_joints, target_rotation, target_translation, lengths, collections, sequence_names
                    )
                    local_metrics["joint_sdf_penetration_reconstruction_m"] = penetration.evaluate(
                        reconstruction_joints, reconstruction_rotation, reconstruction_translation, lengths, collections, sequence_names
                    )
                for key, value in local_metrics.items():
                    batch_metrics[key] = batch_metrics.get(key, 0.0) + value * batch_size
            sample_count += batch_size
        if sample_count == 0:
            raise RuntimeError("LIGHT evaluation loader produced no sequences")
        reference = np.concatenate(reference_embeddings)
        prediction = np.concatenate(prediction_embeddings)
        diversity_pairs = 300 if len(reference) > 300 else 50
        metrics = {f"light_{key}": value / sample_count for key, value in batch_metrics.items()}
        metrics.update(
            {
                "light_fid": _frechet_distance(reference, prediction),
                "light_diversity_real": light_diversity(reference, diversity_pairs),
                "light_diversity_reconstruction": light_diversity(prediction, diversity_pairs),
            }
        )
        metrics["light_diversity_gap"] = abs(
            metrics["light_diversity_reconstruction"] - metrics["light_diversity_real"]
        )
        if include_matching:
            text = np.concatenate(text_embeddings)
            metrics["light_matching_real"] = light_matching_score(text, reference)
            metrics["light_matching_reconstruction"] = light_matching_score(text, prediction)
        return metrics
