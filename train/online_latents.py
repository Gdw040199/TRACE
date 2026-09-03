# Adapted from MotionHiFlow's latent normalization workflow for a frozen temporal VAE.
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import torch

from model.hoi_flow.streams import STREAMS
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.temporal import latent_lengths, temporal_mask


class StreamLatentNormalizer:
    def __init__(
        self, statistics: Mapping[str, Mapping[str, torch.Tensor]], device: torch.device
    ) -> None:
        if set(statistics) != set(STREAMS):
            raise KeyError(f"Expected statistics for {STREAMS}")
        self.mean = {
            name: statistics[name]["mean"].to(device).view(1, -1, 1) for name in STREAMS
        }
        self.std = {
            name: statistics[name]["std"].to(device).view(1, -1, 1).clamp_min(1e-6)
            for name in STREAMS
        }

    def normalize(self, latents: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            name: (latents[name] - self.mean[name]) / self.std[name] for name in STREAMS
        }

    def denormalize(
        self, latents: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            name: latents[name] * self.std[name] + self.mean[name] for name in STREAMS
        }


@torch.no_grad()
def load_or_compute_latent_statistics(
    path: str | Path,
    vae: SplitTemporalVAE,
    loader: Iterable[Mapping[str, object]],
    device: torch.device,
    vae_checkpoint: str | Path,
) -> dict[str, dict[str, torch.Tensor]]:
    path = Path(path)
    checkpoint_path = Path(vae_checkpoint).resolve()
    checkpoint_signature = _checkpoint_signature(checkpoint_path)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (
            not isinstance(payload, Mapping)
            or payload.get("vae_checkpoint") != checkpoint_signature
        ):
            raise ValueError(
                f"Latent statistics do not match the selected VAE checkpoint: {path}"
            )
        return _validate_statistics(payload.get("statistics"), path)
    vae.eval()
    totals: dict[str, torch.Tensor] = {}
    square_totals: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    for batch in loader:
        motion = batch.get("motion")
        lengths = batch.get("lengths")
        if not isinstance(motion, torch.Tensor) or not isinstance(
            lengths, torch.Tensor
        ):
            raise TypeError(
                "Latent-statistics loader requires motion and lengths tensors"
            )
        motion = motion.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True).long()
        encoded = vae.encode(motion, sample_posterior=False)
        stream_lengths = latent_lengths(lengths, vae.downsample_levels)
        for name in STREAMS:
            values = encoded[name]["mean"].float()
            mask = (
                temporal_mask(stream_lengths, values.shape[-1])
                .unsqueeze(1)
                .to(values.dtype)
            )
            current_total = (values * mask).sum(dim=(0, 2)).cpu()
            current_square_total = (values.square() * mask).sum(dim=(0, 2)).cpu()
            current_count = mask.sum().cpu()
            totals[name] = (
                totals.get(name, torch.zeros_like(current_total)) + current_total
            )
            square_totals[name] = (
                square_totals.get(name, torch.zeros_like(current_square_total))
                + current_square_total
            )
            counts[name] = (
                counts.get(name, torch.zeros_like(current_count)) + current_count
            )
    if set(totals) != set(STREAMS):
        raise RuntimeError(
            "Could not compute statistics because the training loader was empty"
        )
    statistics = {
        name: {
            "mean": totals[name] / counts[name].clamp_min(1.0),
            "std": (
                square_totals[name] / counts[name].clamp_min(1.0)
                - (totals[name] / counts[name].clamp_min(1.0)).square()
            )
            .clamp_min(1e-8)
            .sqrt(),
        }
        for name in STREAMS
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": "direct_online_latent_stats_v1",
            "vae_checkpoint": checkpoint_signature,
            "statistics": statistics,
        },
        path,
    )
    return statistics


def encode_posterior_means(
    vae: SplitTemporalVAE,
    motion: torch.Tensor,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    with torch.inference_mode(), torch.autocast(
        device_type=motion.device.type,
        dtype=amp_dtype,
        enabled=amp_dtype is not None and motion.device.type == "cuda",
    ):
        encoded = vae.encode(motion, sample_posterior=False)
    return {name: encoded[name]["mean"].detach().clone() for name in STREAMS}


def _checkpoint_signature(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {path}")
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _validate_statistics(
    payload: object, path: Path
) -> dict[str, dict[str, torch.Tensor]]:
    if not isinstance(payload, Mapping) or set(payload) != set(STREAMS):
        raise ValueError(f"Invalid latent statistics: {path}")
    statistics: dict[str, dict[str, torch.Tensor]] = {}
    for name in STREAMS:
        values = payload[name]
        if (
            not isinstance(values, Mapping)
            or "mean" not in values
            or "std" not in values
        ):
            raise ValueError(f"Latent statistics are missing {name} mean/std: {path}")
        statistics[name] = {
            "mean": torch.as_tensor(values["mean"], dtype=torch.float32),
            "std": torch.as_tensor(values["std"], dtype=torch.float32).clamp_min(1e-6),
        }
    return statistics
