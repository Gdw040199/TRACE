# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/tma/models/architectures/temos/textencoder/distillbert_actor.py
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .light_motion_encoder import PositionalEncoding


class LIGHTTextEncoder(nn.Module):
    def __init__(
        self,
        model_path: str = "./models/distilbert-base-uncased",
        latent_dim: int = 256,
        feedforward_dim: int = 1024,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer, logging
        except ImportError as error:
            raise RuntimeError("LIGHT Matching Score requires transformers; install requirements.txt") from error
        logging.set_verbosity_error()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.text_model = AutoModel.from_pretrained(model_path, local_files_only=True)
        for parameter in self.text_model.parameters():
            parameter.requires_grad = False
        self.projection = nn.Sequential(nn.ReLU(), nn.Linear(self.text_model.config.hidden_size, latent_dim))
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

    def forward(self, texts: Sequence[str]) -> torch.distributions.Normal:
        encoded = self.tokenizer(list(texts), return_tensors="pt", padding=True)
        encoded = {key: value.to(self.text_model.device) for key, value in encoded.items()}
        hidden = self.text_model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].to(dtype=torch.bool)
        projected = self.projection(hidden).permute(1, 0, 2)
        batch_size = projected.shape[1]
        mean_token = self.mu_token.expand(batch_size, -1)
        logvar_token = self.logvar_token.expand(batch_size, -1)
        sequence = torch.cat((mean_token.unsqueeze(0), logvar_token.unsqueeze(0), projected), dim=0)
        token_mask = torch.ones((batch_size, 2), dtype=torch.bool, device=projected.device)
        encoded_sequence = self.seqTransEncoder(
            self.sequence_pos_encoding(sequence),
            src_key_padding_mask=~torch.cat((token_mask, mask), dim=1),
        )
        return torch.distributions.Normal(encoded_sequence[0], encoded_sequence[1].exp().pow(0.5))
