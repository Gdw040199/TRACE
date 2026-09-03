# Project checkpoint utilities for the split temporal VAE.
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.latent_hoi import SplitTemporalVAE


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_checkpoint_config(checkpoint_path: str | Path) -> dict[str, object]:
    checkpoint_path = Path(checkpoint_path)
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing training config next to checkpoint: {config_path}")
    return json.loads(config_path.read_text())


def load_vae_checkpoint(
    checkpoint_path: str | Path,
    config: dict[str, object],
    device: torch.device,
) -> SplitTemporalVAE:
    checkpoint_path = Path(checkpoint_path)
    loss_weight_keys = (
        "object_stream_weight",
        "object_geometry_weight",
        "object_translation_weight",
        "object_rotation_weight",
        "velocity_weight",
        "fk_weight",
    )
    model = SplitTemporalVAE(
        width=int(config["width"]),
        body_latent_dim=int(config["body_latent_dim"]),
        hand_latent_dim=int(config["hand_latent_dim"]),
        object_latent_dim=int(config["object_latent_dim"]),
        downsample_levels=int(config["downsample_levels"]),
        dropout=float(config["dropout"]),
        loss_weights={key: float(config[key]) for key in loss_weight_keys if key in config},
    ).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if payload.get("layout_version") != model.layout.checkpoint_version:
        raise ValueError(
            "This checkpoint predates the corrected LIGHT layout "
            "body[0:66] + hand[66:186] + object[186:195] and cannot be evaluated."
        )
    model.load_state_dict(payload["model"])
    normalization_path = checkpoint_path.parent / "normalization.npz"
    if normalization_path.exists():
        with np.load(normalization_path) as normalization:
            model.set_normalization(
                torch.from_numpy(np.asarray(normalization["mean"], dtype=np.float32)),
                torch.from_numpy(np.asarray(normalization["std"], dtype=np.float32)),
            )
    model.eval()
    return model
