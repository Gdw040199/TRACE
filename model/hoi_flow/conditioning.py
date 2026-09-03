# Adapted from LIGHT's text/BPS conditioning in model/light.py and MotionHiFlow's frozen text-conditioning interface.
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch import nn


@dataclass(frozen=True)
class FlowCondition:
    tokens: torch.Tensor
    token_mask: torch.Tensor
    global_embedding: torch.Tensor


class HOIConditionEncoder(nn.Module):
    def __init__(
        self,
        text_model_path: str | Path,
        hidden_size: int,
        bps_dim: int = 3072,
        max_text_tokens: int = 64,
        freeze_text: bool = True,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise ImportError("Install transformers to train text-conditioned latent flows") from error
        self.tokenizer = AutoTokenizer.from_pretrained(str(text_model_path), local_files_only=True)
        self.text_model = AutoModel.from_pretrained(str(text_model_path), local_files_only=True)
        self.max_text_tokens = max_text_tokens
        self.freeze_text = freeze_text
        if freeze_text:
            for parameter in self.text_model.parameters():
                parameter.requires_grad_(False)
            self.text_model.eval()
        text_dimension = int(self.text_model.config.hidden_size)
        self.text_projection = nn.Linear(text_dimension, hidden_size)
        self.bps_projection = nn.Sequential(
            nn.LayerNorm(bps_dim),
            nn.Linear(bps_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.global_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def train(self, mode: bool = True) -> "HOIConditionEncoder":
        super().train(mode)
        if self.freeze_text:
            self.text_model.eval()
        return self

    def forward(
        self,
        captions: Sequence[str],
        obj_bps: torch.Tensor,
        drop_probability: float = 0.0,
    ) -> FlowCondition:
        encoded = self.tokenizer(
            list(captions),
            padding=True,
            truncation=True,
            max_length=self.max_text_tokens,
            return_tensors="pt",
        )
        device = obj_bps.device
        encoded = {name: value.to(device) for name, value in encoded.items()}
        context = torch.no_grad() if self.freeze_text else torch.enable_grad()
        with context:
            text_hidden = self.text_model(**encoded).last_hidden_state
        text_tokens = self.text_projection(text_hidden)
        text_mask = encoded["attention_mask"].bool()
        bps = obj_bps.float().reshape(obj_bps.shape[0], -1)
        expected_bps_dim = int(self.bps_projection[0].normalized_shape[0])
        if bps.shape[1] != expected_bps_dim:
            raise ValueError(f"Expected obj_bps dimension {expected_bps_dim}, got {bps.shape[1]}")
        bps_token = self.bps_projection(bps).unsqueeze(1)
        tokens = torch.cat((text_tokens, bps_token), dim=1)
        token_mask = torch.cat((text_mask, torch.ones_like(text_mask[:, :1])), dim=1)
        pooled = (text_tokens * text_mask.unsqueeze(-1)).sum(dim=1) / text_mask.sum(dim=1, keepdim=True).clamp_min(1)
        global_embedding = self.global_projection(pooled + bps_token.squeeze(1))
        if drop_probability > 0.0:
            drop = torch.rand(tokens.shape[0], device=device) < drop_probability
            tokens = tokens.masked_fill(drop[:, None, None], 0.0)
            global_embedding = global_embedding.masked_fill(drop[:, None], 0.0)
        return FlowCondition(tokens=tokens, token_mask=token_mask, global_embedding=global_embedding)
