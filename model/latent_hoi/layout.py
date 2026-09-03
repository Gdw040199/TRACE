# Adapted from LIGHT's 195-D body, hand, and object representation in model/light.py.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass(frozen=True)
class HOIStreamLayout:
    motion_dim: int = 195
    body_end: int = 66
    hand_position_end: int = 156
    hand_rotation_end: int = 186
    object_end: int = 195

    @property
    def checkpoint_version(self) -> str:
        return "light_body66_hand120_object9_v1"

    @property
    def object_start(self) -> int:
        return self.hand_rotation_end

    @property
    def object_rotation_end(self) -> int:
        return self.object_start + 6

    @property
    def stream_dims(self) -> dict[str, int]:
        return {"body": 66, "hand": 120, "object": 9}

    def to_btd(self, motion: torch.Tensor) -> torch.Tensor:
        if motion.ndim == 4:
            if motion.shape[1] != self.motion_dim or motion.shape[2] != 1:
                raise ValueError("Expected motion shaped [batch, 195, 1, time]")
            return motion.squeeze(2).transpose(1, 2).contiguous()
        if motion.ndim != 3:
            raise ValueError("Expected motion shaped [batch, time, 195] or [batch, 195, 1, time]")
        if motion.shape[-1] == self.motion_dim:
            return motion.contiguous()
        if motion.shape[1] == self.motion_dim:
            return motion.transpose(1, 2).contiguous()
        raise ValueError("Could not locate the 195-D feature axis in motion")

    def split(self, motion: torch.Tensor) -> dict[str, torch.Tensor]:
        motion = self.to_btd(motion)
        return {
            "body": motion[..., : self.body_end],
            "hand": motion[..., self.body_end : self.object_start],
            "object": motion[..., self.object_start : self.object_end],
        }

    def merge(self, streams: Mapping[str, torch.Tensor]) -> torch.Tensor:
        missing = set(self.stream_dims).difference(streams)
        if missing:
            raise KeyError(f"Missing streams: {sorted(missing)}")
        body, hand, obj = streams["body"], streams["hand"], streams["object"]
        if body.shape[:-1] != hand.shape[:-1] or body.shape[:-1] != obj.shape[:-1]:
            raise ValueError("All stream tensors must have matching batch and time dimensions")
        if body.shape[-1] != 66 or hand.shape[-1] != 120 or obj.shape[-1] != 9:
            raise ValueError("Stream feature dimensions must be body=66, hand=120, object=9")
        return torch.cat([body, hand, obj], dim=-1)
