# Adapted from LLaDA-V/train/llava/model/multimodal_resampler/perceiver.py for masked HOI sequence resampling.
from __future__ import annotations

import torch
from torch import nn


class TemporalSlotResampler(nn.Module):
    """Compress valid three-stream HOI features into a fixed number of slots."""

    def __init__(
        self,
        hidden_size: int,
        slots: int,
        heads: int,
        depth: int,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if hidden_size % heads:
            raise ValueError(f"hidden_size={hidden_size} must divide heads={heads}")
        if slots < 1 or depth < 1:
            raise ValueError("Temporal resampler requires at least one slot and one layer")
        self.hidden_size = hidden_size
        self.slots = nn.Parameter(torch.randn(1, slots, hidden_size) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(
                nn.ModuleDict(
                {
                    "query_norm": nn.LayerNorm(hidden_size),
                    "context_norm": nn.LayerNorm(hidden_size),
                    "cross_attention": nn.MultiheadAttention(hidden_size, heads, batch_first=True),
                    "self_norm": nn.LayerNorm(hidden_size),
                    "self_attention": nn.MultiheadAttention(hidden_size, heads, batch_first=True),
                    "ffn_norm": nn.LayerNorm(hidden_size),
                    "ffn": nn.Sequential(
                        nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
                        nn.GELU(approximate="tanh"),
                        nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
                    ),
                }
                )
            )
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected [batch, tokens, hidden] features, got {tuple(features.shape)}")
        if valid.shape != features.shape[:2]:
            raise ValueError(f"Expected valid mask {features.shape[:2]}, got {tuple(valid.shape)}")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("Every sample must contain at least one valid HOI token")
        slots = self.slots.expand(features.shape[0], -1, -1)
        padding_mask = ~valid.bool()
        for layer in self.layers:
            query = layer["query_norm"](slots)
            context = layer["context_norm"](features)
            attended, _ = layer["cross_attention"](
                query,
                context,
                context,
                key_padding_mask=padding_mask,
                need_weights=False,
            )
            slots = slots + attended
            normalized = layer["self_norm"](slots)
            attended, _ = layer["self_attention"](normalized, normalized, normalized, need_weights=False)
            slots = slots + attended
            slots = slots + layer["ffn"](layer["ffn_norm"](slots))
        return self.output_norm(slots)
