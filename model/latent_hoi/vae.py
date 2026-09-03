# Adapted from https://github.com/ai-lh/MotionHiFlow/blob/e0a1605/src/arch/vae/model.py
from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from .layout import HOIStreamLayout
from .losses import (
    body_kinematic_loss,
    denormalize,
    masked_l1,
    masked_smooth_l1,
    object_rotation_loss,
    velocity_loss,
)
from .temporal import TemporalDecoder, TemporalEncoder, latent_lengths, temporal_mask


class TemporalStreamVAE(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        latent_dim: int,
        width: int,
        downsample_levels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = TemporalEncoder(feature_dim, latent_dim, width, downsample_levels, dropout)
        self.decoder = TemporalDecoder(feature_dim, latent_dim, width, downsample_levels, dropout)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x.transpose(1, 2))

    def decode(self, z: torch.Tensor, target_length: int) -> torch.Tensor:
        return self.decoder(z, target_length).transpose(1, 2)


class SplitTemporalVAE(nn.Module):
    stream_names = ("body", "hand", "object")

    def __init__(
        self,
        width: int = 256,
        body_latent_dim: int = 128,
        hand_latent_dim: int = 128,
        object_latent_dim: int = 64,
        downsample_levels: int = 2,
        dropout: float = 0.0,
        loss_weights: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.layout = HOIStreamLayout()
        self.downsample_levels = downsample_levels
        latent_dims = {
            "body": body_latent_dim,
            "hand": hand_latent_dim,
            "object": object_latent_dim,
        }
        self.streams = nn.ModuleDict(
            {
                name: TemporalStreamVAE(
                    self.layout.stream_dims[name],
                    latent_dims[name],
                    width,
                    downsample_levels,
                    dropout,
                )
                for name in self.stream_names
            }
        )
        self.loss_weights = {
            "object_stream_weight": 0.25,
            "object_geometry_weight": 0.25,
            "object_translation_weight": 1.0,
            "object_rotation_weight": 1.0,
            "velocity_weight": 0.05,
            "fk_weight": 0.1,
        }
        if loss_weights is not None:
            self.loss_weights.update({name: float(value) for name, value in loss_weights.items()})
        self.register_buffer("motion_mean", torch.zeros(self.layout.motion_dim), persistent=False)
        self.register_buffer("motion_std", torch.ones(self.layout.motion_dim), persistent=False)

    @property
    def latent_dims(self) -> dict[str, int]:
        return {name: self.streams[name].encoder.to_stats.out_channels // 2 for name in self.stream_names}

    def encode(
        self,
        motion: torch.Tensor,
        sample_posterior: bool = False,
    ) -> dict[str, dict[str, torch.Tensor]]:
        motion = self.layout.to_btd(motion)
        encoded: dict[str, dict[str, torch.Tensor]] = {}
        for name, x in self.layout.split(motion).items():
            mean, logvar = self.streams[name].encode(x)
            logvar = logvar.clamp(min=-12.0, max=8.0)
            latent = self.reparameterize(mean, logvar) if sample_posterior else mean
            encoded[name] = {"mean": mean, "logvar": logvar, "latent": latent}
        return encoded

    def decode(self, latents: Mapping[str, torch.Tensor], target_length: int) -> torch.Tensor:
        streams = {
            name: self.streams[name].decode(latents[name], target_length)
            for name in self.stream_names
        }
        return self.layout.merge(streams)

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        mean = mean.detach().reshape(-1).to(device=self.motion_mean.device, dtype=self.motion_mean.dtype)
        std = std.detach().reshape(-1).to(device=self.motion_std.device, dtype=self.motion_std.dtype)
        if mean.shape != self.motion_mean.shape or std.shape != self.motion_std.shape:
            raise ValueError(f"Expected 195-D normalization statistics, got mean={mean.shape}, std={std.shape}")
        self.motion_mean.copy_(mean)
        self.motion_std.copy_(std.clamp_min(1e-6))

    def forward(
        self,
        motion: torch.Tensor,
        lengths: torch.Tensor | None = None,
        sample_posterior: bool | None = None,
    ) -> dict[str, object]:
        target = self.layout.to_btd(motion)
        if sample_posterior is None:
            sample_posterior = self.training
        posterior = self.encode(target, sample_posterior=sample_posterior)
        latents = {name: posterior[name]["latent"] for name in self.stream_names}
        reconstruction = self.decode(latents, target.shape[1])
        if lengths is None:
            lengths = torch.full(
                (target.shape[0],), target.shape[1], device=target.device, dtype=torch.long
            )
        lengths = lengths.to(target.device, dtype=torch.long).clamp_(min=1, max=target.shape[1])
        return {
            "target": target,
            "reconstruction": reconstruction,
            "posterior": posterior,
            "lengths": lengths,
            "latent_lengths": latent_lengths(lengths, self.downsample_levels),
        }

    @staticmethod
    def reparameterize(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        standard_deviation = torch.exp(0.5 * logvar.float())
        return mean.float() + torch.randn_like(mean.float()) * standard_deviation

    def loss(self, output: Mapping[str, object], beta: float) -> dict[str, torch.Tensor]:
        target = output["target"]
        reconstruction = output["reconstruction"]
        lengths = output["lengths"]
        posterior = output["posterior"]
        if not isinstance(target, torch.Tensor) or not isinstance(reconstruction, torch.Tensor):
            raise TypeError("VAE output does not contain tensors for target and reconstruction")
        if not isinstance(lengths, torch.Tensor) or not isinstance(posterior, dict):
            raise TypeError("VAE output does not contain valid posterior statistics")

        mask = temporal_mask(lengths, target.shape[1])
        predicted_streams = self.layout.split(reconstruction)
        target_streams = self.layout.split(target)
        body_loss = masked_l1(predicted_streams["body"], target_streams["body"], mask)
        hand_loss = masked_l1(predicted_streams["hand"], target_streams["hand"], mask)
        object_loss = masked_l1(predicted_streams["object"], target_streams["object"], mask)
        reconstruction_loss = masked_l1(reconstruction, target, mask)
        object_stream_weight = self.loss_weights["object_stream_weight"]
        balanced_reconstruction = (body_loss + hand_loss + object_stream_weight * object_loss) / (
            2.0 + object_stream_weight
        )
        raw_reconstruction = denormalize(reconstruction.float(), self.motion_mean.float(), self.motion_std.float())
        raw_target = denormalize(target.float(), self.motion_mean.float(), self.motion_std.float())
        raw_prediction_streams = self.layout.split(raw_reconstruction)
        raw_target_streams = self.layout.split(raw_target)
        object_translation_loss = masked_smooth_l1(
            raw_prediction_streams["object"][..., 6:], raw_target_streams["object"][..., 6:], mask
        )
        object_rotation = object_rotation_loss(
            raw_prediction_streams["object"], raw_target_streams["object"], mask
        )
        object_geometry_loss = (
            self.loss_weights["object_translation_weight"] * object_translation_loss
            + self.loss_weights["object_rotation_weight"] * object_rotation
        )
        position_features = torch.cat(
            (raw_reconstruction[..., : self.layout.hand_position_end], raw_prediction_streams["object"][..., 6:]), dim=-1
        )
        target_position_features = torch.cat(
            (raw_target[..., : self.layout.hand_position_end], raw_target_streams["object"][..., 6:]), dim=-1
        )
        temporal_velocity_loss = velocity_loss(position_features, target_position_features, lengths)
        fk_loss = body_kinematic_loss(raw_reconstruction, raw_target, mask)
        kl_terms = []
        for name in self.stream_names:
            values = posterior[name]
            mean, logvar = values["mean"].float(), values["logvar"].float()
            stream_lengths = latent_lengths(lengths, self.downsample_levels)
            stream_mask = temporal_mask(stream_lengths, mean.shape[-1]).unsqueeze(1)
            kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1.0)
            kl_terms.append((kl * stream_mask).sum() / (stream_mask.sum().clamp_min(1) * mean.shape[1]))
        kl_loss = torch.stack(kl_terms).mean()
        total = (
            reconstruction_loss
            + object_stream_weight * object_loss
            + self.loss_weights["object_geometry_weight"] * object_geometry_loss
            + self.loss_weights["velocity_weight"] * temporal_velocity_loss
            + self.loss_weights["fk_weight"] * fk_loss
            + beta * kl_loss
        )
        return {
            "total": total,
            "reconstruction": reconstruction_loss,
            "balanced_reconstruction": balanced_reconstruction,
            "body_reconstruction": body_loss,
            "hand_reconstruction": hand_loss,
            "object_reconstruction": object_loss,
            "object_translation_loss": object_translation_loss,
            "object_rotation_loss": object_rotation,
            "object_geometry_loss": object_geometry_loss,
            "velocity_loss": temporal_velocity_loss,
            "fk_loss": fk_loss,
            "kl": kl_loss,
        }
