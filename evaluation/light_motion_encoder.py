# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/tma/models/architectures/temos/motionencoder/actor.py
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, dimension: int, dropout: float = 0.1, max_length: int = 5000) -> None:
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(torch.arange(0, dimension, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / dimension))
        encoding = torch.zeros(max_length, dimension)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("pe", encoding.unsqueeze(1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.dropout(values + self.pe[: values.shape[0]])


class LIGHTMotionEncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int = 549,
        latent_dim: int = 256,
        feedforward_dim: int = 1024,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.skel_embedding = nn.Linear(feature_dim, latent_dim)
        self.mu_token = nn.Parameter(torch.randn(latent_dim))
        self.logvar_token = nn.Parameter(torch.randn(latent_dim))
        self.sequence_pos_encoding = PositionalEncoding(latent_dim, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
        )
        self.seqTransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, features: torch.Tensor, lengths: Sequence[int]) -> torch.distributions.Normal:
        batch_size, frames, _ = features.shape
        length_tensor = torch.as_tensor(lengths, device=features.device)
        mask = torch.arange(frames, device=features.device).unsqueeze(0) < length_tensor.unsqueeze(1)
        embedded = self.skel_embedding(features).permute(1, 0, 2)
        mean_token = self.mu_token.expand(batch_size, -1)
        logvar_token = self.logvar_token.expand(batch_size, -1)
        sequence = torch.cat((mean_token.unsqueeze(0), logvar_token.unsqueeze(0), embedded), dim=0)
        token_mask = torch.ones((batch_size, 2), dtype=torch.bool, device=features.device)
        encoded = self.seqTransEncoder(
            self.sequence_pos_encoding(sequence), src_key_padding_mask=~torch.cat((token_mask, mask), dim=1)
        )
        return torch.distributions.Normal(encoded[0], encoded[1].exp().pow(0.5))
