from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import nn


DURATION_CHECKPOINT_VERSION = 2


def quantize_frame_lengths(
    lengths: torch.Tensor,
    unit_length: int = 4,
    max_frames: int = 300,
) -> torch.Tensor:
    if unit_length < 1 or max_frames < 1:
        raise ValueError("unit_length and max_frames must be positive")
    return (
        torch.round(lengths / int(unit_length)) * int(unit_length)
    ).clamp(min=min(int(unit_length), int(max_frames)), max=int(max_frames)).long()


class FrozenTextEncoder(nn.Module):
    def __init__(
        self,
        model_path: str | Path,
        max_text_tokens: int = 64,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "Install transformers to use the duration estimator"
            ) from error
        self.model_path = str(model_path)
        self.max_text_tokens = int(max_text_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True
        )
        self.text_model = AutoModel.from_pretrained(
            self.model_path, local_files_only=True
        )
        for parameter in self.text_model.parameters():
            parameter.requires_grad_(False)
        self.text_model.eval()
        self.embedding_dim = int(self.text_model.config.hidden_size)

    def train(self, mode: bool = True) -> "FrozenTextEncoder":
        super().train(mode)
        self.text_model.eval()
        return self

    @torch.inference_mode()
    def forward(self, captions: Sequence[str]) -> torch.Tensor:
        if not captions:
            raise ValueError("At least one caption is required")
        encoded = self.tokenizer(
            list(captions),
            padding=True,
            truncation=True,
            max_length=self.max_text_tokens,
            return_tensors="pt",
        )
        device = next(self.text_model.parameters()).device
        encoded = {name: value.to(device) for name, value in encoded.items()}
        hidden = self.text_model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].to(dtype=hidden.dtype).unsqueeze(-1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


class DurationEstimatorHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 512,
        unit_length: int = 4,
        max_frames: int = 300,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.unit_length = int(unit_length)
        self.max_frames = int(max_frames)
        if self.embedding_dim < 1 or self.hidden_dim < 1:
            raise ValueError("Duration estimator dimensions must be positive")
        if self.unit_length < 1 or self.max_frames < 1:
            raise ValueError("unit_length and max_frames must be positive")
        self.minimum_frames = min(self.unit_length, self.max_frames)
        self.network = nn.Sequential(
            nn.LayerNorm(self.embedding_dim),
            nn.Linear(self.embedding_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2 or embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected duration embeddings [batch, {self.embedding_dim}], "
                f"got {tuple(embeddings.shape)}"
            )
        normalized = torch.sigmoid(self.network(embeddings).squeeze(-1))
        return self.minimum_frames + normalized * (
            self.max_frames - self.minimum_frames
        )

    @torch.inference_mode()
    def predict_frames(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return quantize_frame_lengths(
            self(embeddings), self.unit_length, self.max_frames
        )


class TextDurationPredictor(nn.Module):
    def __init__(
        self,
        text_encoder: FrozenTextEncoder,
        head: DurationEstimatorHead,
    ) -> None:
        super().__init__()
        if text_encoder.embedding_dim != head.embedding_dim:
            raise ValueError(
                "Text encoder and duration head embedding dimensions do not match"
            )
        self.text_encoder = text_encoder
        self.head = head

    def train(self, mode: bool = True) -> "TextDurationPredictor":
        super().train(mode)
        self.text_encoder.eval()
        return self

    def forward(self, captions: Sequence[str]) -> torch.Tensor:
        return self.head(self.text_encoder(captions))

    @torch.inference_mode()
    def predict_frames(
        self,
        captions: Sequence[str],
    ) -> torch.Tensor:
        embeddings = self.text_encoder(captions)
        return self.head.predict_frames(embeddings)

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: torch.device,
        text_model_path: str | Path | None = None,
    ) -> "TextDurationPredictor":
        payload = torch.load(
            Path(checkpoint_path), map_location="cpu", weights_only=False
        )
        if int(payload.get("schema_version", -1)) != DURATION_CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported duration checkpoint: {checkpoint_path}")
        config = payload.get("config")
        head_state = payload.get("head")
        if not isinstance(config, Mapping) or not isinstance(head_state, Mapping):
            raise ValueError("Duration checkpoint lacks config or head state")
        resolved_text_path = text_model_path or config.get("text_model_path")
        if not resolved_text_path:
            raise ValueError("A local text model path is required")
        encoder = FrozenTextEncoder(
            resolved_text_path,
            max_text_tokens=int(config.get("max_text_tokens", 64)),
        ).to(device)
        head = DurationEstimatorHead(
            embedding_dim=encoder.embedding_dim,
            hidden_dim=int(config.get("hidden_dim", 512)),
            unit_length=int(config.get("unit_length", 4)),
            max_frames=int(config.get("max_frames", 300)),
            dropout=float(config.get("dropout", 0.1)),
        ).to(device)
        head.load_state_dict(head_state, strict=True)
        predictor = cls(encoder, head).to(device)
        predictor.eval()
        return predictor
