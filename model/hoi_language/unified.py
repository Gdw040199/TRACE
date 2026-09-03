# Adapted from MotionGPT3's frozen-motion branch and LLaDA-V's continuous prefix connector.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from torch import nn

from model.hoi_flow import FlowCondition, STREAMS, TriStreamCouplingDiT

from .resampler import TemporalSlotResampler

if TYPE_CHECKING:
    from .language_model import LLaDAContinuousPrefixModel


class FrozenHOIStateEncoder(nn.Module):
    """Read clean normalized VAE latents through the frozen direct-flow DiT."""

    def __init__(self, flow: TriStreamCouplingDiT) -> None:
        super().__init__()
        self.flow = flow
        for parameter in self.flow.parameters():
            parameter.requires_grad_(False)
        self.flow.eval()

    def train(self, mode: bool = True) -> "FrozenHOIStateEncoder":
        super().train(False)
        self.flow.eval()
        return self

    @torch.no_grad()
    def forward(
        self,
        normalized_latents: Mapping[str, torch.Tensor],
        stream_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = stream_lengths.shape[0]
        length = normalized_latents["body"].shape[-1]
        dtype = normalized_latents["body"].dtype
        condition = FlowCondition(
            tokens=torch.zeros((batch, 1, self.flow.hidden_size), device=stream_lengths.device, dtype=dtype),
            token_mask=torch.ones((batch, 1), device=stream_lengths.device, dtype=torch.bool),
            global_embedding=torch.zeros((batch, self.flow.hidden_size), device=stream_lengths.device, dtype=dtype),
        )
        timestep = torch.ones(batch, device=stream_lengths.device, dtype=dtype)
        states, _, valid = self.flow.encode_states(normalized_latents, timestep, condition, stream_lengths)
        return (
            torch.cat([states[name] for name in STREAMS], dim=1),
            torch.cat([valid for _ in STREAMS], dim=1),
        )


class UnifiedHOILanguageModel(nn.Module):
    """Frozen continuous HOI generator features connected to LLaDA via slots."""

    def __init__(
        self,
        flow: TriStreamCouplingDiT,
        language: LLaDAContinuousPrefixModel,
        slots: int,
        resampler_heads: int,
        resampler_depth: int,
        resampler_mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.hoi_encoder = FrozenHOIStateEncoder(flow)
        self.readout_stream_embedding = nn.Parameter(torch.empty(len(STREAMS), 1, flow.hidden_size))
        nn.init.normal_(self.readout_stream_embedding, std=0.02)
        self.resampler = TemporalSlotResampler(
            flow.hidden_size,
            slots,
            resampler_heads,
            resampler_depth,
            resampler_mlp_ratio,
        )
        self.prefix_projection = nn.Sequential(
            nn.LayerNorm(flow.hidden_size),
            nn.Linear(flow.hidden_size, language.hidden_size),
        )
        self.language = language

    def trainable_groups(self) -> dict[str, list[nn.Parameter]]:
        bridge = [self.readout_stream_embedding] + list(self.resampler.parameters()) + list(self.prefix_projection.parameters())
        return {
            "bridge": [parameter for parameter in bridge if parameter.requires_grad],
            "language": self.language.trainable_parameters(),
        }

    def bridge_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: value.detach().cpu()
            for name, value in {
                "readout_stream_embedding": self.readout_stream_embedding,
                **{f"resampler.{name}": tensor for name, tensor in self.resampler.state_dict().items()},
                **{f"prefix_projection.{name}": tensor for name, tensor in self.prefix_projection.state_dict().items()},
            }.items()
        }

    def load_bridge_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        stream_embedding = state.get("readout_stream_embedding")
        if stream_embedding is None:
            raise KeyError("Missing readout_stream_embedding in unified HOI-language bridge checkpoint")
        resampler = {name.removeprefix("resampler."): value for name, value in state.items() if name.startswith("resampler.")}
        projection = {
            name.removeprefix("prefix_projection."): value
            for name, value in state.items()
            if name.startswith("prefix_projection.")
        }
        with torch.no_grad():
            self.readout_stream_embedding.copy_(stream_embedding.to(self.readout_stream_embedding))
        self.resampler.load_state_dict(resampler, strict=True)
        self.prefix_projection.load_state_dict(projection, strict=True)

    def encode_prefix(
        self,
        normalized_latents: Mapping[str, torch.Tensor],
        stream_lengths: torch.Tensor,
        enabled_streams: Sequence[str] | None = None,
    ) -> torch.Tensor:
        features, valid = self.hoi_encoder(normalized_latents, stream_lengths)
        stream_length = features.shape[1] // len(STREAMS)
        if enabled_streams is not None:
            unknown = set(enabled_streams).difference(STREAMS)
            if unknown or not enabled_streams:
                raise ValueError(f"enabled_streams must be a non-empty subset of {STREAMS}, got {enabled_streams}")
            valid = valid.clone()
            for index, name in enumerate(STREAMS):
                if name not in enabled_streams:
                    valid[:, index * stream_length : (index + 1) * stream_length] = False
        stream_embedding = torch.cat(
            [self.readout_stream_embedding[index].expand(1, stream_length, -1) for index in range(len(STREAMS))],
            dim=1,
        )
        features = features + stream_embedding.to(dtype=features.dtype)
        slots = self.resampler(features.float(), valid)
        return self.prefix_projection(slots).to(dtype=next(self.language.model.parameters()).dtype)

    def forward(
        self,
        normalized_latents: Mapping[str, torch.Tensor],
        stream_lengths: torch.Tensor,
        prompts: list[str],
        targets: list[str],
        mask_mode: str = "random",
    ) -> torch.Tensor:
        prefix = self.encode_prefix(normalized_latents, stream_lengths)
        return self.language(prompts, targets, prefix, mask_mode)

    def training_objective(
        self,
        normalized_latents: Mapping[str, torch.Tensor],
        stream_lengths: torch.Tensor,
        prompts: list[str],
        targets: list[str],
        mask_mode: str,
        negative_indices: torch.Tensor | None = None,
        negative_valid: torch.Tensor | None = None,
        grounding_margin: float = 0.0,
        grounding_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        prefix = self.encode_prefix(normalized_latents, stream_lengths)
        positive, denoising_batch = self.language.training_losses(prompts, targets, prefix, mask_mode)
        denoising = positive.mean()
        grounding = denoising.new_zeros(())
        grounding_gap = denoising.new_zeros(())
        if negative_indices is not None and negative_valid is not None and bool(negative_valid.any()):
            negative = self.language.denoising_losses(denoising_batch, prefix[negative_indices])
            valid_positive = positive[negative_valid]
            valid_negative = negative[negative_valid]
            grounding = torch.relu(float(grounding_margin) + valid_positive - valid_negative).mean()
            grounding_gap = (valid_negative - valid_positive).mean()
        return {
            "total": denoising + float(grounding_weight) * grounding,
            "denoising": denoising,
            "grounding": grounding,
            "grounding_gap": grounding_gap,
        }
