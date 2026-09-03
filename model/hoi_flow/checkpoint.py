from __future__ import annotations

from collections.abc import Mapping
import warnings

import torch
from torch import nn


LEGACY_COMPLETION_ONLY_KEYS = frozenset({"observed_embedding.weight"})


def _is_any_stream_only_key(name: str) -> bool:
    return (
        name.startswith("observation_state_embedding.")
        or name.startswith("task_embedding.")
        or ".completion_adapters." in name
    )


def load_text_to_hoi_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[str, ...]:
    expected = set(model.state_dict())
    supplied = set(state_dict)
    missing = expected - supplied
    unexpected = supplied - expected
    unsupported = unexpected - LEGACY_COMPLETION_ONLY_KEYS
    if missing or unsupported:
        model.load_state_dict(state_dict, strict=True)
    ignored = tuple(sorted(unexpected & LEGACY_COMPLETION_ONLY_KEYS))
    filtered = {
        name: value for name, value in state_dict.items() if name not in ignored
    }
    model.load_state_dict(filtered, strict=True)
    if ignored:
        warnings.warn(
            "Ignoring removed temporal-completion checkpoint state: "
            + ", ".join(ignored),
            stacklevel=2,
        )
    return ignored


def initialize_any_stream_from_text_to_hoi(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> tuple[str, ...]:
    """Strictly inherit every shared Text2HOI tensor and leave only new adapters."""
    if not bool(getattr(model, "any_stream_conditioning", False)):
        raise ValueError("Text2HOI upcycling requires an Any-Stream model")
    expected_state = model.state_dict()
    unexpected = sorted(set(state_dict) - set(expected_state))
    unsupported = [
        name for name in unexpected if name not in LEGACY_COMPLETION_ONLY_KEYS
    ]
    if unsupported:
        raise RuntimeError(
            "Text2HOI checkpoint contains unsupported model tensors: "
            + ", ".join(unsupported)
        )
    shared_missing = sorted(
        name
        for name in expected_state
        if name not in state_dict and not _is_any_stream_only_key(name)
    )
    if shared_missing:
        raise RuntimeError(
            "Text2HOI checkpoint is missing shared backbone tensors: "
            + ", ".join(shared_missing)
        )
    incompatible_shapes = sorted(
        name
        for name, value in state_dict.items()
        if name in expected_state and value.shape != expected_state[name].shape
    )
    if incompatible_shapes:
        raise RuntimeError(
            "Text2HOI checkpoint architecture does not match Any-Stream: "
            + ", ".join(incompatible_shapes)
        )
    filtered = {
        name: value for name, value in state_dict.items() if name in expected_state
    }
    incompatible = model.load_state_dict(filtered, strict=False)
    missing = tuple(sorted(incompatible.missing_keys))
    if incompatible.unexpected_keys or any(
        not _is_any_stream_only_key(name) for name in missing
    ):
        raise RuntimeError(
            "Unexpected Text2HOI upcycling incompatibility: "
            f"missing={missing}, unexpected={tuple(incompatible.unexpected_keys)}"
        )
    return missing
