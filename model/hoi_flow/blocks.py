# Adapted from LIGHT's model/rope_decoder.py, MotionHiFlow's src/arch/dit/transformer.py, and HY-Motion's hymotion/network/hymotion_mmdit.py.
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


def zero_linear(linear: nn.Linear) -> nn.Linear:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


def sinusoidal_embedding(values: torch.Tensor, dimension: int) -> torch.Tensor:
    if dimension < 2:
        raise ValueError("Sinusoidal embeddings require dimension >= 2")
    half = dimension // 2
    frequency = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=values.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = values.float().unsqueeze(-1) * frequency
    embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return F.pad(embedding, (0, dimension - embedding.shape[-1]))


def temporal_embedding(
    length: int, dimension: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    positions = torch.arange(length, device=device)
    return sinusoidal_embedding(positions, dimension).to(dtype=dtype).unsqueeze(0)


def lengths_to_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    positions = torch.arange(max_length, device=lengths.device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.epsilon = epsilon

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        variance = values.float().square().mean(dim=-1, keepdim=True)
        return (
            values
            * torch.rsqrt(variance + self.epsilon).to(dtype=values.dtype)
            * self.weight.to(dtype=values.dtype)
        )


@dataclass(frozen=True)
class Modulation:
    shift: torch.Tensor
    scale: torch.Tensor
    gate: torch.Tensor


class AdaLNZero(nn.Module):
    def __init__(self, dimension: int, count: int) -> None:
        super().__init__()
        self.count = count
        self.projection = nn.Sequential(
            nn.SiLU(), zero_linear(nn.Linear(dimension, count * 3 * dimension))
        )

    def forward(self, condition: torch.Tensor) -> tuple[Modulation, ...]:
        chunks = self.projection(condition).chunk(self.count * 3, dim=-1)
        return tuple(
            Modulation(*chunks[index * 3 : (index + 1) * 3])
            for index in range(self.count)
        )


def modulate(values: torch.Tensor, modulation: Modulation) -> torch.Tensor:
    return values * (1.0 + modulation.scale.unsqueeze(1)) + modulation.shift.unsqueeze(
        1
    )


def scaled_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_valid: torch.Tensor,
    dropout: float,
) -> torch.Tensor:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("Attention inputs must be split into heads")
    batch, heads, query_length, head_dimension = query.shape
    key_length = key.shape[2]
    if key_valid.shape != (batch, key_length):
        raise ValueError(
            f"Expected key mask {(batch, key_length)}, got {tuple(key_valid.shape)}"
        )
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=key_valid[:, None, None, :],
        dropout_p=dropout,
        is_causal=False,
    )
    return output.transpose(1, 2).reshape(batch, query_length, head_dimension * heads)


class MultiHeadProjection(nn.Module):
    def __init__(self, dimension: int, heads: int, bias: bool = True) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError(f"dimension={dimension} must divide heads={heads}")
        self.dimension = dimension
        self.heads = heads
        self.head_dimension = dimension // heads
        self.qkv = nn.Linear(dimension, 3 * dimension, bias=bias)
        self.q_norm = RMSNorm(self.head_dimension)
        self.k_norm = RMSNorm(self.head_dimension)

    def forward(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = values.shape
        query, key, value = self.qkv(values).chunk(3, dim=-1)
        shape = (batch, length, self.heads, self.head_dimension)
        query = self.q_norm(query.reshape(shape)).transpose(1, 2)
        key = self.k_norm(key.reshape(shape)).transpose(1, 2)
        value = value.reshape(shape).transpose(1, 2)
        return query, key, value


class FeedForward(nn.Module):
    def __init__(self, dimension: int, multiplier: float, dropout: float) -> None:
        super().__init__()
        hidden = int(dimension * multiplier)
        self.layers = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class MMDiTDoubleBlock(nn.Module):
    def __init__(
        self, dimension: int, heads: int, mlp_ratio: float, dropout: float
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.motion_modulation = AdaLNZero(dimension, count=2)
        self.condition_modulation = AdaLNZero(dimension, count=2)
        self.motion_norm1 = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.condition_norm1 = nn.LayerNorm(
            dimension, elementwise_affine=False, eps=1e-6
        )
        self.motion_attention = MultiHeadProjection(dimension, heads)
        self.condition_attention = MultiHeadProjection(dimension, heads)
        self.motion_output = nn.Linear(dimension, dimension)
        self.condition_output = nn.Linear(dimension, dimension)
        self.motion_norm2 = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.condition_norm2 = nn.LayerNorm(
            dimension, elementwise_affine=False, eps=1e-6
        )
        self.motion_ffn = FeedForward(dimension, mlp_ratio, dropout)
        self.condition_ffn = FeedForward(dimension, mlp_ratio, dropout)

    def forward(
        self,
        motion: torch.Tensor,
        condition_tokens: torch.Tensor,
        adapter: torch.Tensor,
        motion_valid: torch.Tensor,
        condition_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        motion_attn_mod, motion_ffn_mod = self.motion_modulation(adapter)
        condition_attn_mod, condition_ffn_mod = self.condition_modulation(adapter)
        motion_input = modulate(self.motion_norm1(motion), motion_attn_mod)
        condition_input = modulate(
            self.condition_norm1(condition_tokens), condition_attn_mod
        )
        motion_q, motion_k, motion_v = self.motion_attention(motion_input)
        condition_q, condition_k, condition_v = self.condition_attention(
            condition_input
        )
        query = torch.cat((motion_q, condition_q), dim=2)
        key = torch.cat((motion_k, condition_k), dim=2)
        value = torch.cat((motion_v, condition_v), dim=2)
        valid = torch.cat((motion_valid, condition_valid), dim=1)
        attention = scaled_attention(
            query, key, value, valid, self.dropout if self.training else 0.0
        )
        motion_attn, condition_attn = attention.split(
            (motion.shape[1], condition_tokens.shape[1]), dim=1
        )
        motion = motion + motion_attn_mod.gate.unsqueeze(1) * self.motion_output(
            motion_attn
        )
        condition_tokens = condition_tokens + condition_attn_mod.gate.unsqueeze(
            1
        ) * self.condition_output(condition_attn)
        motion = motion + motion_ffn_mod.gate.unsqueeze(1) * self.motion_ffn(
            modulate(self.motion_norm2(motion), motion_ffn_mod)
        )
        condition_tokens = condition_tokens + condition_ffn_mod.gate.unsqueeze(
            1
        ) * self.condition_ffn(
            modulate(self.condition_norm2(condition_tokens), condition_ffn_mod)
        )
        return motion * motion_valid.unsqueeze(
            -1
        ), condition_tokens * condition_valid.unsqueeze(-1)


class DiTSelfBlock(nn.Module):
    def __init__(
        self, dimension: int, heads: int, mlp_ratio: float, dropout: float
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.modulation = AdaLNZero(dimension, count=1)
        self.norm = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.attention = MultiHeadProjection(dimension, heads)
        self.output = nn.Linear(dimension, dimension)
        self.ffn = FeedForward(dimension, mlp_ratio, dropout)

    def forward(
        self, values: torch.Tensor, adapter: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        (attention_modulation,) = self.modulation(adapter)
        normalized = modulate(self.norm(values), attention_modulation)
        query, key, value = self.attention(normalized)
        attended = scaled_attention(
            query, key, value, valid, self.dropout if self.training else 0.0
        )
        output = self.output(attended)
        output = output + self.ffn(normalized)
        return (
            values + attention_modulation.gate.unsqueeze(1) * output
        ) * valid.unsqueeze(-1)


class ConditionCrossAttention(nn.Module):
    def __init__(self, dimension: int, heads: int) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError(f"dimension={dimension} must divide heads={heads}")
        self.heads = heads
        self.head_dimension = dimension // heads
        self.modulation = AdaLNZero(dimension, count=1)
        self.query_norm = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.context_norm = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.query = nn.Linear(dimension, dimension)
        self.key_value = nn.Linear(dimension, 2 * dimension)
        self.output = nn.Linear(dimension, dimension)

    def forward(
        self,
        values: torch.Tensor,
        context: torch.Tensor,
        adapter: torch.Tensor,
        valid: torch.Tensor,
        context_valid: torch.Tensor,
    ) -> torch.Tensor:
        (modulation,) = self.modulation(adapter)
        query_input = modulate(self.query_norm(values), modulation)
        context_input = self.context_norm(context)
        batch, query_length, _ = query_input.shape
        context_length = context_input.shape[1]
        query = (
            self.query(query_input)
            .reshape(batch, query_length, self.heads, self.head_dimension)
            .transpose(1, 2)
        )
        key, value = self.key_value(context_input).chunk(2, dim=-1)
        key = key.reshape(
            batch, context_length, self.heads, self.head_dimension
        ).transpose(1, 2)
        value = value.reshape(
            batch, context_length, self.heads, self.head_dimension
        ).transpose(1, 2)
        attended = scaled_attention(query, key, value, context_valid, 0.0)
        return (
            values + modulation.gate.unsqueeze(1) * self.output(attended)
        ) * valid.unsqueeze(-1)


class DiTFinalLayer(nn.Module):
    def __init__(self, dimension: int, output_dimension: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(
            nn.SiLU(), zero_linear(nn.Linear(dimension, 2 * dimension))
        )
        self.output = zero_linear(nn.Linear(dimension, output_dimension))

    def forward(
        self, values: torch.Tensor, adapter: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        shift, scale = self.modulation(adapter).chunk(2, dim=-1)
        values = self.norm(values) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.output(values) * valid.unsqueeze(-1)
