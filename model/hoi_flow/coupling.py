# Adapted from LIGHT's FullMultimodalDecoder, InterGen's reciprocal updates, and HY-Motion's MMDiT joint attention.
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .blocks import (
    AdaLNZero,
    ConditionCrossAttention,
    FeedForward,
    MultiHeadProjection,
    lengths_to_mask,
    modulate,
    scaled_attention,
    sinusoidal_embedding,
    temporal_embedding,
    zero_linear,
)
from .conditioning import FlowCondition
from .streams import STREAMS
from .tasks import (
    completion_target_mask,
    task_indices_from_observation_mask,
    validate_observation_mask,
)


StreamAdapters = Mapping[str, torch.Tensor]


class CompletionAdapter(nn.Module):
    """Zero-initialized task residual that preserves a pretrained backbone."""

    def __init__(self, hidden_size: int, bottleneck_size: int) -> None:
        super().__init__()
        if bottleneck_size < 1:
            raise ValueError("Completion adapter bottleneck must be positive")
        self.norm = nn.LayerNorm(
            hidden_size,
            elementwise_affine=False,
            eps=1e-6,
        )
        self.down = nn.Linear(hidden_size, bottleneck_size)
        self.activation = nn.SiLU()
        self.up = zero_linear(nn.Linear(bottleneck_size, hidden_size))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.up(self.activation(self.down(self.norm(values))))


def _validate_latents(
    latents: Mapping[str, torch.Tensor], latent_dims: Mapping[str, int]
) -> tuple[int, int]:
    if set(latents) != set(STREAMS):
        raise KeyError(f"Expected latent streams {STREAMS}, got {tuple(latents)}")
    batch = latents["body"].shape[0]
    length = latents["body"].shape[-1]
    for name in STREAMS:
        expected = (batch, latent_dims[name], length)
        if tuple(latents[name].shape) != expected:
            raise ValueError(
                f"Expected {name} latent shape {expected}, got {tuple(latents[name].shape)}"
            )
    return batch, length


class MoCECouplingOutput(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        latent_dims: Mapping[str, int],
        num_experts: int,
        top_experts: int,
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("MoCE requires at least two experts")
        if not 1 <= top_experts <= num_experts:
            raise ValueError("top_experts must be between one and num_experts")
        self.num_experts = num_experts
        self.top_experts = top_experts
        self.norm = nn.ModuleDict(
            {
                name: nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
                for name in STREAMS
            }
        )
        self.modulation = nn.Sequential(
            nn.SiLU(), zero_linear(nn.Linear(hidden_size, 2 * hidden_size))
        )
        self.router = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.SiLU(), nn.Linear(hidden_size, num_experts)
        )
        self.experts = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        name: zero_linear(nn.Linear(hidden_size, latent_dims[name]))
                        for name in STREAMS
                    }
                )
                for _ in range(num_experts)
            ]
        )
        self.routing_balance_loss = torch.tensor(0.0)

    def forward(
        self,
        states: Mapping[str, torch.Tensor],
        adapters: StreamAdapters,
        valid: torch.Tensor,
        task_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pooled_states = []
        for name in STREAMS:
            pooled_states.append(
                (states[name] * valid.unsqueeze(-1)).sum(dim=1)
                / valid.sum(dim=1, keepdim=True).clamp_min(1)
            )
        pooled_adapter = torch.stack([adapters[name] for name in STREAMS], dim=1).mean(
            dim=1
        )
        router_input = torch.stack(pooled_states, dim=1).mean(dim=1) + pooled_adapter
        if task_embedding is not None:
            router_input = router_input + task_embedding
        weights = self.router(router_input).softmax(dim=-1)
        if self.top_experts < self.num_experts:
            values, indices = weights.topk(self.top_experts, dim=-1)
            sparse_weights = torch.zeros_like(weights).scatter(1, indices, values)
            weights = sparse_weights / sparse_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-6)
        expert_usage = weights.mean(dim=0)
        self.routing_balance_loss = (
            expert_usage - 1.0 / self.num_experts
        ).square().sum() * self.num_experts
        output: dict[str, torch.Tensor] = {}
        for name in STREAMS:
            shift, scale = self.modulation(adapters[name]).chunk(2, dim=-1)
            output[name] = sum(
                weights[:, expert_index, None, None]
                * expert[name](
                    self.norm[name](states[name]) * (1.0 + scale.unsqueeze(1))
                    + shift.unsqueeze(1)
                ).transpose(1, 2)
                for expert_index, expert in enumerate(self.experts)
            ) * valid.unsqueeze(1)
        return output


class TriStreamCouplingBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
        completion_adapter_dim: int = 0,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.modulations = nn.ModuleDict(
            {name: AdaLNZero(hidden_size, count=2) for name in STREAMS}
        )
        self.norm1 = nn.ModuleDict(
            {
                name: nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
                for name in STREAMS
            }
        )
        self.attention = nn.ModuleDict(
            {name: MultiHeadProjection(hidden_size, heads) for name in STREAMS}
        )
        self.attention_output = nn.ModuleDict(
            {name: nn.Linear(hidden_size, hidden_size) for name in STREAMS}
        )
        self.norm2 = nn.ModuleDict(
            {
                name: nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
                for name in STREAMS
            }
        )
        self.ffn = nn.ModuleDict(
            {name: FeedForward(hidden_size, mlp_ratio, dropout) for name in STREAMS}
        )
        self.cross_condition = nn.ModuleDict(
            {name: ConditionCrossAttention(hidden_size, heads) for name in STREAMS}
        )
        self.completion_adapters = (
            nn.ModuleDict(
                {
                    name: CompletionAdapter(hidden_size, completion_adapter_dim)
                    for name in STREAMS
                }
            )
            if completion_adapter_dim > 0
            else None
        )

    def forward(
        self,
        states: Mapping[str, torch.Tensor],
        adapters: StreamAdapters,
        valid: torch.Tensor,
        condition: FlowCondition,
        completion_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        mods = {name: self.modulations[name](adapters[name]) for name in STREAMS}
        projections = {
            name: self.attention[name](
                modulate(self.norm1[name](states[name]), mods[name][0])
            )
            for name in STREAMS
        }
        query = torch.cat([projections[name][0] for name in STREAMS], dim=2)
        key = torch.cat([projections[name][1] for name in STREAMS], dim=2)
        value = torch.cat([projections[name][2] for name in STREAMS], dim=2)
        joint_valid = torch.cat([valid for _ in STREAMS], dim=1)
        attended = scaled_attention(
            query, key, value, joint_valid, self.dropout if self.training else 0.0
        )
        attended_streams = attended.split(states["body"].shape[1], dim=1)
        updated: dict[str, torch.Tensor] = {}
        for index, name in enumerate(STREAMS):
            attention_modulation, ffn_modulation = mods[name]
            state = states[name] + attention_modulation.gate.unsqueeze(
                1
            ) * self.attention_output[name](attended_streams[index])
            state = self.cross_condition[name](
                state,
                condition.tokens.to(dtype=state.dtype),
                adapters[name],
                valid,
                condition.token_mask.bool(),
            )
            state = state + ffn_modulation.gate.unsqueeze(1) * self.ffn[name](
                modulate(self.norm2[name](state), ffn_modulation)
            )
            if self.completion_adapters is not None:
                if completion_targets is None:
                    raise ValueError(
                        "Completion adapters require explicit target-stream masks"
                    )
                target_gate = completion_targets[:, index, None, None].to(
                    dtype=state.dtype
                )
                state = state + target_gate * self.completion_adapters[name](state)
            updated[name] = state * valid.unsqueeze(-1)
        return updated


class TriStreamCouplingDiT(nn.Module):
    def __init__(
        self,
        latent_dims: Mapping[str, int],
        hidden_size: int,
        heads: int,
        layers: int,
        num_experts: int = 4,
        top_experts: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        any_stream_conditioning: bool = False,
        completion_adapter_dim: int = 64,
    ) -> None:
        super().__init__()
        if set(latent_dims) != set(STREAMS):
            raise ValueError(
                f"Expected latent dimensions for {STREAMS}, got {tuple(latent_dims)}"
            )
        self.latent_dims = {name: int(latent_dims[name]) for name in STREAMS}
        self.hidden_size = hidden_size
        self.any_stream_conditioning = bool(any_stream_conditioning)
        self.completion_adapter_dim = (
            int(completion_adapter_dim) if self.any_stream_conditioning else 0
        )
        if self.any_stream_conditioning and self.completion_adapter_dim < 1:
            raise ValueError("Any-Stream conditioning requires completion adapters")
        self.input_projections = nn.ModuleDict(
            {name: nn.Linear(self.latent_dims[name], hidden_size) for name in STREAMS}
        )
        self.stream_embedding = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(1, 1, hidden_size)) for name in STREAMS}
        )
        self.time_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.observation_state_embedding = (
            nn.Embedding(2, hidden_size) if self.any_stream_conditioning else None
        )
        self.task_embedding = (
            nn.Embedding(1 + len(STREAMS), hidden_size)
            if self.any_stream_conditioning
            else None
        )
        if self.observation_state_embedding is not None:
            nn.init.zeros_(self.observation_state_embedding.weight)
        if self.task_embedding is not None:
            nn.init.zeros_(self.task_embedding.weight)
        self.blocks = nn.ModuleList(
            [
                TriStreamCouplingBlock(
                    hidden_size,
                    heads,
                    mlp_ratio,
                    dropout,
                    completion_adapter_dim=self.completion_adapter_dim,
                )
                for _ in range(layers)
            ]
        )
        self.output = MoCECouplingOutput(
            hidden_size, self.latent_dims, num_experts, top_experts
        )

    @property
    def routing_balance_loss(self) -> torch.Tensor:
        return self.output.routing_balance_loss

    def any_stream_parameter_names(self) -> tuple[str, ...]:
        """Names of parameters absent from a Text2HOI-only checkpoint."""
        if not self.any_stream_conditioning:
            return ()
        return tuple(
            name
            for name, _ in self.named_parameters()
            if name.startswith("observation_state_embedding.")
            or name.startswith("task_embedding.")
            or ".completion_adapters." in name
        )

    def encode_states(
        self,
        latents: Mapping[str, torch.Tensor],
        timestep: torch.Tensor,
        condition: FlowCondition,
        lengths: torch.Tensor,
        observation_mask: torch.Tensor | None = None,
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        torch.Tensor,
    ]:
        """Return frozen tri-stream features before the MoCE velocity heads."""
        batch, length = _validate_latents(latents, self.latent_dims)
        if timestep.ndim == 0:
            timestep = timestep.expand(batch)
        if timestep.shape != (batch,):
            raise ValueError(
                f"Expected timestep shape {(batch,)}, got {tuple(timestep.shape)}"
            )
        observed = validate_observation_mask(
            observation_mask,
            batch,
            latents["body"].device,
        )
        if bool(observed.any()) and not self.any_stream_conditioning:
            raise ValueError(
                "Observed streams require a model with any_stream_conditioning=True"
            )
        task_indices = task_indices_from_observation_mask(observed)
        completion_targets = completion_target_mask(observed)
        valid = lengths_to_mask(lengths, length)
        states: dict[str, torch.Tensor] = {}
        for name in STREAMS:
            state = self.input_projections[name](latents[name].transpose(1, 2))
            position_embedding = temporal_embedding(
                length, self.hidden_size, state.device, state.dtype
            )
            state = state + position_embedding + self.stream_embedding[name]
            states[name] = state * valid.unsqueeze(-1)
        anchored_states = {name: state for name, state in states.items()}
        adapters: dict[str, torch.Tensor] = {}
        global_embedding = condition.global_embedding.to(dtype=states["body"].dtype)
        task_embedding = (
            self.task_embedding(task_indices).to(dtype=states["body"].dtype)
            if self.task_embedding is not None
            else None
        )
        for stream_index, name in enumerate(STREAMS):
            stream_time = torch.where(
                observed[:, stream_index],
                torch.ones_like(timestep),
                timestep,
            )
            adapter = self.time_projection(
                sinusoidal_embedding(stream_time, self.hidden_size).to(
                    dtype=states["body"].dtype
                )
            )
            adapter = adapter + global_embedding
            if self.observation_state_embedding is not None:
                adapter = adapter + self.observation_state_embedding(
                    observed[:, stream_index].long()
                ).to(dtype=adapter.dtype)
            if task_embedding is not None:
                adapter = adapter + task_embedding
            adapters[name] = adapter
        for block in self.blocks:
            states = block(
                states,
                adapters,
                valid,
                condition,
                completion_targets=completion_targets
                if self.any_stream_conditioning
                else None,
            )
            if self.any_stream_conditioning:
                states = {
                    name: torch.where(
                        observed[:, stream_index, None, None],
                        anchored_states[name],
                        states[name],
                    )
                    for stream_index, name in enumerate(STREAMS)
                }
        return states, adapters, valid

    def forward(
        self,
        latents: Mapping[str, torch.Tensor],
        timestep: torch.Tensor,
        condition: FlowCondition,
        lengths: torch.Tensor,
        observation_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch = latents["body"].shape[0]
        observed = validate_observation_mask(
            observation_mask,
            batch,
            latents["body"].device,
        )
        states, adapters, valid = self.encode_states(
            latents,
            timestep,
            condition,
            lengths,
            observation_mask=observation_mask,
        )
        task_embedding = (
            self.task_embedding(task_indices_from_observation_mask(observed)).to(
                dtype=states["body"].dtype
            )
            if self.task_embedding is not None
            else None
        )
        output = self.output(states, adapters, valid, task_embedding=task_embedding)
        if self.any_stream_conditioning:
            output = {
                name: torch.where(
                    observed[:, stream_index, None, None],
                    torch.zeros_like(output[name]),
                    output[name],
                )
                for stream_index, name in enumerate(STREAMS)
            }
        return output
