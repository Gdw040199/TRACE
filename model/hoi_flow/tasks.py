# Four-task conditional-flow formulation for the paper-facing HOI generation modes.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .flow_matching import interpolate
from .streams import STREAMS


@dataclass(frozen=True)
class AnyStreamTask:
    name: str
    observed_streams: tuple[str, ...]
    weight: float

    @property
    def generated_streams(self) -> tuple[str, ...]:
        return tuple(name for name in STREAMS if name not in self.observed_streams)

    @property
    def observation_mask(self) -> tuple[bool, bool, bool]:
        return tuple(name in self.observed_streams for name in STREAMS)  # type: ignore[return-value]


ANY_STREAM_TASKS = (
    AnyStreamTask("text_to_hoi", (), 2.0),
    AnyStreamTask("body_hand_to_object", ("body", "hand"), 1.0),
    AnyStreamTask("body_object_to_hand", ("body", "object"), 1.0),
    AnyStreamTask("hand_object_to_body", ("hand", "object"), 1.0),
)
ANY_STREAM_TASK_BY_NAME = {task.name: task for task in ANY_STREAM_TASKS}


@dataclass(frozen=True)
class AnyStreamTaskBatch:
    indices: torch.Tensor
    observation_mask: torch.Tensor

    def fractions(self) -> dict[str, torch.Tensor]:
        return {
            f"task_fraction_{task.name}": (self.indices == index).float().mean()
            for index, task in enumerate(ANY_STREAM_TASKS)
        }


class AnyStreamTaskSampler:
    def __init__(
        self,
        text_to_hoi_weight: float = 2.0,
        completion_weight: float = 1.0,
    ) -> None:
        values = (float(text_to_hoi_weight), float(completion_weight))
        if any(value <= 0.0 or not value.is_integer() for value in values):
            raise ValueError("Any-Stream schedule weights must be positive integers")
        self.tasks = tuple(
            AnyStreamTask(
                task.name,
                task.observed_streams,
                values[0] if not task.observed_streams else values[1],
            )
            for task in ANY_STREAM_TASKS
        )
        weights = torch.tensor(
            [task.weight for task in self.tasks], dtype=torch.float64
        )
        self.probabilities = weights / weights.sum()
        self._schedule = torch.tensor(
            [
                task_index
                for task_index, task in enumerate(self.tasks)
                for _ in range(int(task.weight))
            ],
            dtype=torch.long,
        )
        self._cursor = 0

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> AnyStreamTaskBatch:
        if batch_size < 1:
            raise ValueError("Any-Stream sampling requires a positive batch size")
        positions = torch.arange(
            self._cursor,
            self._cursor + batch_size,
            dtype=torch.long,
            device=device,
        )
        schedule = self._schedule.to(device=device)
        indices = schedule.index_select(0, positions.remainder(schedule.numel()))
        self._cursor = (self._cursor + batch_size) % int(schedule.numel())
        permutation = torch.randperm(
            batch_size,
            device=device,
            generator=generator,
        )
        indices = indices.index_select(0, permutation)
        masks = task_observation_masks(device).index_select(0, indices)
        return AnyStreamTaskBatch(indices=indices, observation_mask=masks)

    def state_dict(self) -> dict[str, int]:
        return {"cursor": int(self._cursor)}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        cursor = int(state.get("cursor", 0))
        if not 0 <= cursor < int(self._schedule.numel()):
            raise ValueError("Any-Stream schedule cursor is out of range")
        self._cursor = cursor


def task_observation_masks(device: torch.device | None = None) -> torch.Tensor:
    return torch.tensor(
        [task.observation_mask for task in ANY_STREAM_TASKS],
        dtype=torch.bool,
        device=device,
    )


def observation_mask_for_task(
    task_name: str,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    try:
        task = ANY_STREAM_TASK_BY_NAME[task_name]
    except KeyError as error:
        raise ValueError(f"Unsupported Any-Stream task: {task_name}") from error
    return (
        torch.tensor(
            task.observation_mask,
            dtype=torch.bool,
            device=device,
        )
        .unsqueeze(0)
        .expand(batch_size, -1)
    )


def build_any_stream_path(
    source: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    timestep: torch.Tensor,
    observation_mask: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if set(source) != set(STREAMS) or set(target) != set(STREAMS):
        raise KeyError(f"Any-Stream paths require latent streams {STREAMS}")
    batch_size = target["body"].shape[0]
    observation_mask = validate_observation_mask(
        observation_mask,
        batch_size,
        target["body"].device,
    )
    path: dict[str, torch.Tensor] = {}
    velocity: dict[str, torch.Tensor] = {}
    for stream_index, name in enumerate(STREAMS):
        noisy = interpolate(source[name], target[name], timestep)
        observed = observation_mask[:, stream_index, None, None]
        path[name] = torch.where(observed, target[name], noisy)
        velocity[name] = torch.where(
            observed,
            torch.zeros_like(target[name]),
            target[name] - source[name],
        )
    return path, velocity


def validate_observation_mask(
    observation_mask: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if observation_mask is None:
        return torch.zeros(
            batch_size,
            len(STREAMS),
            dtype=torch.bool,
            device=device,
        )
    if observation_mask.shape != (batch_size, len(STREAMS)):
        raise ValueError(
            f"Expected observation mask {(batch_size, len(STREAMS))}, "
            f"got {tuple(observation_mask.shape)}"
        )
    if observation_mask.dtype != torch.bool:
        raise TypeError("Observation masks must be boolean")
    observation_mask = observation_mask.to(device=device)
    observed_counts = observation_mask.sum(dim=1)
    supported = (observed_counts == 0) | (observed_counts == len(STREAMS) - 1)
    if not bool(supported.all()):
        raise ValueError(
            "Any-Stream supports Text2HOI or exactly one missing body/hand/object "
            "stream; one-observed and all-observed masks are not trained"
        )
    return observation_mask


def task_indices_from_observation_mask(observation_mask: torch.Tensor) -> torch.Tensor:
    """Map supported observation masks to the four explicit task identities."""
    observation_mask = validate_observation_mask(
        observation_mask,
        observation_mask.shape[0],
        observation_mask.device,
    )
    task_indices = torch.zeros(
        observation_mask.shape[0],
        dtype=torch.long,
        device=observation_mask.device,
    )
    completion = observation_mask.sum(dim=1) == len(STREAMS) - 1
    if bool(completion.any()):
        missing_stream = (~observation_mask[completion]).long().argmax(dim=1)
        # Task zero is Text2HOI; body/hand/object completions are one/two/three.
        task_indices[completion] = missing_stream + 1
    return task_indices


def completion_target_mask(observation_mask: torch.Tensor) -> torch.Tensor:
    """Return a one-hot missing-stream mask, with all zeros for Text2HOI."""
    observation_mask = validate_observation_mask(
        observation_mask,
        observation_mask.shape[0],
        observation_mask.device,
    )
    completion = observation_mask.sum(dim=1, keepdim=True) == len(STREAMS) - 1
    return (~observation_mask) & completion
