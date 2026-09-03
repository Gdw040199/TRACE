# Adapted from facebookresearch/flow_matching conditional optimal-transport paths.
from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from .blocks import lengths_to_mask
from .streams import STREAMS


def interpolate(
    source: torch.Tensor, target: torch.Tensor, timestep: torch.Tensor
) -> torch.Tensor:
    if source.shape != target.shape:
        raise ValueError(
            f"Source and target shapes differ: {tuple(source.shape)} vs {tuple(target.shape)}"
        )
    if timestep.ndim != 1 or timestep.shape[0] != source.shape[0]:
        raise ValueError("Timestep must have shape [batch]")
    return (1.0 - timestep[:, None, None]) * source + timestep[:, None, None] * target


def flow_target(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if source.shape != target.shape:
        raise ValueError("Source and target must have identical shapes")
    return target - source


def masked_flow_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    lengths: torch.Tensor,
    train_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "Flow prediction and target must be [batch, channels, time] with matching shapes"
        )
    valid = lengths_to_mask(lengths, prediction.shape[-1])
    if train_mask is not None:
        if train_mask.shape != valid.shape:
            raise ValueError(
                f"Expected train mask {tuple(valid.shape)}, got {tuple(train_mask.shape)}"
            )
        valid = valid & train_mask
    weight = valid.unsqueeze(1).to(dtype=prediction.dtype)
    denominator = (weight.sum() * prediction.shape[1]).clamp_min(1.0)
    return ((prediction - target).square() * weight).sum() / denominator


def summed_stream_flow_mse(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    lengths: torch.Tensor,
    observation_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if set(prediction) != set(target):
        raise KeyError("Prediction and target flow streams must match")
    if observation_mask is None:
        losses = {
            name: masked_flow_mse(prediction[name], target[name], lengths)
            for name in prediction
        }
        return sum(losses.values()), losses
    batch_size = lengths.shape[0]
    if observation_mask.shape != (batch_size, len(STREAMS)):
        raise ValueError(
            f"Expected observation mask {(batch_size, len(STREAMS))}, "
            f"got {tuple(observation_mask.shape)}"
        )
    if observation_mask.dtype != torch.bool:
        raise TypeError("Observation masks must be boolean")
    per_sample = per_sample_stream_flow_mse(prediction, target, lengths)
    generated = ~observation_mask
    active_count = generated.sum(dim=1).clamp_min(1)
    per_sample_total = torch.stack(
        [per_sample[name] for name in STREAMS],
        dim=1,
    )
    per_sample_total = (
        per_sample_total * generated.to(dtype=per_sample_total.dtype)
    ).sum(dim=1)
    # Preserve the legacy Text2HOI sum-of-three scale while giving every
    # completion example equal optimization weight instead of one third.
    total = (
        per_sample_total
        * (len(STREAMS) / active_count.to(dtype=per_sample_total.dtype))
    ).mean()
    losses: dict[str, torch.Tensor] = {}
    for stream_index, name in enumerate(STREAMS):
        active = generated[:, stream_index]
        denominator = active.sum().clamp_min(1).to(dtype=per_sample[name].dtype)
        losses[name] = (
            per_sample[name] * active.to(dtype=per_sample[name].dtype)
        ).sum() / denominator
    return total, losses


def per_sample_stream_flow_mse(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    lengths: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if set(prediction) != set(target) or set(prediction) != set(STREAMS):
        raise KeyError(f"Per-sample flow loss requires streams {STREAMS}")
    output: dict[str, torch.Tensor] = {}
    for name in STREAMS:
        if prediction[name].shape != target[name].shape or prediction[name].ndim != 3:
            raise ValueError(
                "Flow prediction and target must be [batch, channels, time] "
                "with matching shapes"
            )
        valid = lengths_to_mask(lengths, prediction[name].shape[-1])
        weight = valid.unsqueeze(1).to(dtype=prediction[name].dtype)
        numerator = ((prediction[name] - target[name]).square() * weight).sum(
            dim=(1, 2)
        )
        denominator = (
            valid.sum(dim=1).to(dtype=prediction[name].dtype)
            * prediction[name].shape[1]
        ).clamp_min(1.0)
        output[name] = numerator / denominator
    return output


@torch.no_grad()
def euler_sample_streams(
    velocity: Callable[
        [Mapping[str, torch.Tensor], torch.Tensor], Mapping[str, torch.Tensor]
    ],
    initial: Mapping[str, torch.Tensor],
    lengths: torch.Tensor,
    steps: int,
    observed_endpoints: Mapping[str, torch.Tensor] | None = None,
    observation_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if steps < 1:
        raise ValueError("Euler sampling requires at least one step")
    if not initial:
        raise ValueError("Euler sampling requires at least one latent stream")
    names = tuple(initial)
    first = next(iter(initial.values()))
    shape = first.shape
    if len(shape) != 3:
        raise ValueError("Joint Euler states must have shape [batch, channels, time]")
    if any(
        value.shape[0] != shape[0] or value.shape[-1] != shape[-1]
        for value in initial.values()
    ):
        raise ValueError(
            "All joint Euler states must share batch and temporal dimensions"
        )
    if (observed_endpoints is None) != (observation_mask is None):
        raise ValueError(
            "Observed endpoints and observation mask must be supplied together"
        )
    if observed_endpoints is not None:
        if set(names) != set(STREAMS):
            raise KeyError(f"Observed sampling requires latent streams {STREAMS}")
        if set(observed_endpoints) != set(names):
            raise KeyError("Observed endpoints must match the sampled latent streams")
        if observation_mask is None or observation_mask.shape != (
            shape[0],
            len(names),
        ):
            raise ValueError(
                f"Expected observation mask {(shape[0], len(names))}, "
                f"got {None if observation_mask is None else tuple(observation_mask.shape)}"
            )
        if observation_mask.dtype != torch.bool:
            raise TypeError("Observation masks must be boolean")
        for name in names:
            if observed_endpoints[name].shape != initial[name].shape:
                raise ValueError(
                    f"Observed {name} endpoint shape must match its initial state"
                )
    state = {name: value.clone() for name, value in initial.items()}
    valid = lengths_to_mask(lengths, shape[-1]).unsqueeze(1)
    if observed_endpoints is not None and observation_mask is not None:
        for name in names:
            stream_index = STREAMS.index(name)
            observed = observation_mask[:, stream_index, None, None]
            state[name] = torch.where(observed, observed_endpoints[name], state[name])
    for step in range(steps):
        timestep = torch.full(
            (shape[0],), step / steps, dtype=first.dtype, device=first.device
        )
        update = velocity(state, timestep)
        if set(update) != set(names):
            raise KeyError(f"Expected velocity streams {names}, got {tuple(update)}")
        next_state: dict[str, torch.Tensor] = {}
        for name in names:
            generated = (state[name] + update[name] * valid / steps) * valid
            if observed_endpoints is not None and observation_mask is not None:
                stream_index = STREAMS.index(name)
                observed = observation_mask[:, stream_index, None, None]
                generated = torch.where(observed, observed_endpoints[name], generated)
            next_state[name] = generated
        state = next_state
    return state
