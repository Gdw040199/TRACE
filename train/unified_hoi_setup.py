# Adapted from evaluation/evaluate_coupling_flow.py checkpoint loading for a frozen direct-flow HOI encoder.
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from evaluation.checkpoint import load_checkpoint_config, load_vae_checkpoint
from model.hoi_flow import (
    STREAMS,
    TriStreamCouplingDiT,
    load_text_to_hoi_state_dict,
)
from model.latent_hoi import SplitTemporalVAE
from train.online_latents import StreamLatentNormalizer


def load_frozen_vae(
    checkpoint_path: str | Path,
    device: torch.device,
) -> SplitTemporalVAE:
    config = load_checkpoint_config(checkpoint_path)
    vae = load_vae_checkpoint(checkpoint_path, config, device)
    for parameter in vae.parameters():
        parameter.requires_grad_(False)
    return vae.eval()


def load_flow_statistics(
    flow_checkpoint: str | Path,
    statistics_path: str | Path | None,
) -> tuple[dict[str, dict[str, torch.Tensor]], Path]:
    checkpoint_path = Path(flow_checkpoint)
    path = Path(statistics_path) if statistics_path else checkpoint_path.parent / "latent_statistics.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing direct-flow latent statistics: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    statistics = payload.get("statistics") if isinstance(payload, Mapping) else None
    if not isinstance(statistics, Mapping) or set(statistics) != set(STREAMS):
        raise ValueError(f"Invalid direct-flow latent statistics: {path}")
    normalized: dict[str, dict[str, torch.Tensor]] = {}
    for name in STREAMS:
        values = statistics[name]
        if not isinstance(values, Mapping) or "mean" not in values or "std" not in values:
            raise ValueError(f"Missing {name} mean/std in direct-flow statistics: {path}")
        normalized[name] = {
            "mean": torch.as_tensor(values["mean"], dtype=torch.float32),
            "std": torch.as_tensor(values["std"], dtype=torch.float32).clamp_min(1e-6),
        }
    return normalized, path


def load_frozen_direct_flow(
    checkpoint_path: str | Path,
    flow_config: Mapping[str, object],
    statistics: Mapping[str, Mapping[str, torch.Tensor]],
    device: torch.device,
) -> TriStreamCouplingDiT:
    latent_dims = {name: int(torch.as_tensor(statistics[name]["mean"]).numel()) for name in STREAMS}
    flow = TriStreamCouplingDiT(
        latent_dims=latent_dims,
        hidden_size=int(flow_config["hidden_size"]),
        heads=int(flow_config["heads"]),
        layers=int(flow_config["layers"]),
        num_experts=int(flow_config["num_experts"]),
        top_experts=int(flow_config["top_experts"]),
        mlp_ratio=float(flow_config["mlp_ratio"]),
        dropout=float(flow_config["dropout"]),
    ).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if payload.get("training_mode") != "direct_joint_flow":
        raise ValueError(f"Not a direct coupling-flow checkpoint: {checkpoint_path}")
    model_state = payload.get("model")
    if not isinstance(model_state, Mapping):
        raise ValueError(f"Direct flow checkpoint does not contain a model state: {checkpoint_path}")
    load_text_to_hoi_state_dict(flow, model_state)
    for parameter in flow.parameters():
        parameter.requires_grad_(False)
    return flow.eval()


def build_normalizer(
    statistics: Mapping[str, Mapping[str, torch.Tensor]],
    device: torch.device,
) -> StreamLatentNormalizer:
    return StreamLatentNormalizer(statistics, device)
