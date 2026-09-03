# Adapted from MotionGPT3/prepare/instructions/template_witht2t_instructions.json with deterministic HOI facts.
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch

from data.latent_hoi import infer_object_category
from geometry import rotation_6d_to_matrix
from model.latent_hoi import HOIStreamLayout


@dataclass(frozen=True)
class HOILanguageInstruction:
    task: str
    prompt: str
    answer: str
    object_category: str


class HOILanguageTaskFactory:
    """Create answerable language targets from captions and raw HOI geometry."""

    def __init__(
        self,
        contact_threshold_m: float = 0.05,
        translation_threshold_m: float = 0.05,
        rotation_threshold_deg: float = 10.0,
        left_hand_indices: Sequence[int] = tuple(range(22, 37)),
        right_hand_indices: Sequence[int] = tuple(range(37, 52)),
        hand_margin_m: float = 0.01,
        caption_weight: int = 3,
        seed: int = 42,
    ) -> None:
        self.contact_threshold_m = float(contact_threshold_m)
        self.translation_threshold_m = float(translation_threshold_m)
        self.rotation_threshold_deg = float(rotation_threshold_deg)
        self.left_hand_indices = tuple(int(index) for index in left_hand_indices)
        self.right_hand_indices = tuple(int(index) for index in right_hand_indices)
        self.hand_margin_m = float(hand_margin_m)
        self.caption_weight = int(caption_weight)
        if self.caption_weight < 1:
            raise ValueError("caption_weight must be positive")
        self.seed = int(seed)
        self.layout = HOIStreamLayout()

    def build(
        self,
        batch: Mapping[str, object],
        epoch: int,
        global_step: int,
        force_task: str | None = None,
    ) -> list[HOILanguageInstruction]:
        raw_motion = _tensor(batch, "motion_raw")
        lengths = _tensor(batch, "lengths").long()
        captions = _strings(batch, "captions")
        sequence_names = _strings(batch, "sequence_names")
        object_points = batch.get("object_points")
        if object_points is not None and not isinstance(object_points, torch.Tensor):
            raise TypeError("object_points must be a tensor when present")
        choices = self._available_tasks(object_points is not None)
        selected_task = (
            force_task
            or choices[
                (self.seed + epoch * 1_000_003 + global_step * 97) % len(choices)
            ]
        )
        tasks = [selected_task] * raw_motion.shape[0]
        requires_geometry = selected_task in {
            "contact",
            "contact_phase",
            "active_hand",
            "event_order",
        }
        facts = self._batch_facts(
            raw_motion, lengths, object_points if requires_geometry else None
        )
        return [
            self._instruction(
                task, caption, infer_object_category(sequence_name), facts[index]
            )
            for index, (task, caption, sequence_name) in enumerate(
                zip(tasks, captions, sequence_names, strict=True)
            )
        ]

    def caption_instructions(
        self, batch: Mapping[str, object]
    ) -> list[HOILanguageInstruction]:
        return self.build(batch, epoch=0, global_step=0, force_task="caption")

    def _available_tasks(self, has_geometry: bool) -> tuple[str, ...]:
        tasks = ("caption",) * self.caption_weight + ("duration", "object_motion")
        return tasks + (
            ("contact", "contact_phase", "active_hand", "event_order")
            if has_geometry
            else ()
        )

    def _instruction(
        self,
        task: str,
        caption: str,
        category: str,
        facts: Mapping[str, object],
    ) -> HOILanguageInstruction:
        if task == "caption":
            return HOILanguageInstruction(
                task, "Describe the human-object interaction.", caption, category
            )
        if task == "duration":
            return HOILanguageInstruction(
                task,
                "How long does this interaction last? Answer in frames.",
                f"The interaction lasts {facts['length']} frames.",
                category,
            )
        if task == "object_motion":
            return HOILanguageInstruction(
                task,
                "Does the object translate, rotate, or both?",
                f"The object {facts['object_motion']}.",
                category,
            )
        if "has_contact" not in facts:
            raise ValueError(f"Task {task} requires object geometry")
        if task == "contact":
            answer = (
                "Yes, the person contacts the object."
                if facts["has_contact"]
                else "No, the person does not contact the object."
            )
            return HOILanguageInstruction(
                task, "Does the person contact the object?", answer, category
            )
        if task == "contact_phase":
            answer = (
                "There is no geometric contact."
                if not facts["has_contact"]
                else f"Contact begins in the {facts['phase']} part of the interaction."
            )
            return HOILanguageInstruction(
                task, "When does contact with the object begin?", answer, category
            )
        if task == "active_hand":
            return HOILanguageInstruction(
                task,
                "Which hand is closer to the object?",
                f"{str(facts['hand']).capitalize()} hand is closer to the object."
                if facts["hand"]
                else "Neither hand is reliably closer to the object.",
                category,
            )
        if task == "event_order":
            motion_onset = facts["motion_onset"]
            if not facts["has_contact"]:
                answer = "No geometric contact occurs."
            elif motion_onset is None:
                answer = "The object has no substantial motion."
            elif int(facts["contact_onset"]) <= int(motion_onset):
                answer = "Contact begins before substantial object motion."
            else:
                answer = "Contact begins after substantial object motion."
            return HOILanguageInstruction(
                task,
                "Does contact begin before or after substantial object motion?",
                answer,
                category,
            )
        raise ValueError(f"Unsupported HOI language task: {task}")

    @torch.no_grad()
    def _batch_facts(
        self,
        motion: torch.Tensor,
        lengths: torch.Tensor,
        object_points: torch.Tensor | None,
    ) -> list[dict[str, object]]:
        batch, frames = motion.shape[:2]
        device = motion.device
        valid = torch.arange(frames, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        batch_index = torch.arange(batch, device=device)
        last_index = (lengths - 1).clamp_min(0)
        rotations = rotation_6d_to_matrix(
            motion[:, :, self.layout.object_start : self.layout.object_rotation_end]
        )
        translations = motion[
            :, :, self.layout.object_rotation_end : self.layout.object_end
        ]
        initial_rotation = rotations[:, :1]
        initial_translation = translations[:, :1]
        last_rotation = rotations[batch_index, last_index]
        last_translation = translations[batch_index, last_index]
        endpoint_translation = torch.linalg.vector_norm(
            last_translation - initial_translation[:, 0], dim=-1
        )
        endpoint_relative = last_rotation.transpose(-1, -2) @ initial_rotation[:, 0]
        endpoint_cosine = (
            (endpoint_relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        ).clamp(-1.0, 1.0)
        endpoint_rotation = torch.arccos(endpoint_cosine) * 180.0 / torch.pi
        translated = endpoint_translation >= self.translation_threshold_m
        rotated = endpoint_rotation >= self.rotation_threshold_deg
        object_motion = torch.where(
            translated & rotated,
            torch.full((batch,), 3, device=device),
            torch.where(
                translated,
                torch.full((batch,), 2, device=device),
                torch.where(
                    rotated,
                    torch.ones(batch, device=device),
                    torch.zeros(batch, device=device),
                ),
            ),
        ).long()
        translation_delta = torch.linalg.vector_norm(
            translations - initial_translation, dim=-1
        )
        relative_rotation = rotations.transpose(-1, -2) @ initial_rotation
        relative_cosine = (
            (relative_rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
        ).clamp(-1.0, 1.0)
        rotation_delta = torch.arccos(relative_cosine) * 180.0 / torch.pi
        motion_frames = valid & (
            (translation_delta >= self.translation_threshold_m)
            | (rotation_delta >= self.rotation_threshold_deg)
        )
        motion_onset = _first_true_index(motion_frames, frames)
        result = (
            torch.stack((lengths, object_motion, motion_onset), dim=1)
            .detach()
            .cpu()
            .tolist()
        )
        facts = [
            {
                "length": int(values[0]),
                "object_motion": (
                    "remains nearly stationary",
                    "rotates",
                    "translates",
                    "both translates and rotates",
                )[int(values[1])],
                "motion_onset": None if int(values[2]) == frames else int(values[2]),
            }
            for values in result
        ]
        if object_points is None:
            return facts
        contact_frames, left_distance, right_distance = self._batched_contact_distances(
            motion,
            rotations,
            translations,
            object_points,
            valid,
        )
        contact_onset = _first_true_index(contact_frames, frames)
        values = (
            torch.stack((contact_onset, left_distance, right_distance), dim=1)
            .detach()
            .cpu()
            .tolist()
        )
        for index, row in enumerate(values):
            onset = int(row[0])
            has_contact = onset != frames
            fraction = onset / max(int(facts[index]["length"]) - 1, 1)
            phase = (
                "early"
                if fraction < 1 / 3
                else "middle"
                if fraction < 2 / 3
                else "late"
            )
            left, right = float(row[1]), float(row[2])
            hand = (
                "left"
                if left + self.hand_margin_m < right
                else "right"
                if right + self.hand_margin_m < left
                else ""
            )
            facts[index].update(
                {
                    "has_contact": has_contact,
                    "contact_onset": onset,
                    "phase": phase if has_contact else "none",
                    "hand": hand,
                }
            )
        return facts

    def _batched_contact_distances(
        self,
        motion: torch.Tensor,
        rotations: torch.Tensor,
        translations: torch.Tensor,
        object_points: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, frames = valid.shape
        inf = torch.tensor(torch.inf, device=motion.device, dtype=motion.dtype)
        frame_distance = torch.full(
            (batch, frames), inf, device=motion.device, dtype=motion.dtype
        )
        left_distance = torch.full(
            (batch,), inf, device=motion.device, dtype=motion.dtype
        )
        right_distance = torch.full(
            (batch,), inf, device=motion.device, dtype=motion.dtype
        )
        joints = motion[:, :, : self.layout.hand_position_end].reshape(
            batch, frames, 52, 3
        )
        for start in range(0, frames, 32):
            stop = min(start + 32, frames)
            object_world = (
                torch.matmul(
                    object_points[:, None], rotations[:, start:stop].transpose(-1, -2)
                )
                + translations[:, start:stop, None]
            )
            distances = torch.cdist(joints[:, start:stop], object_world)
            current_valid = valid[:, start:stop]
            frame_distance[:, start:stop] = distances.amin(dim=(2, 3)).masked_fill(
                ~current_valid, inf
            )
            left = (
                distances[:, :, self.left_hand_indices]
                .amin(dim=(1, 2, 3))
                .masked_fill(~current_valid.any(dim=1), inf)
            )
            right = (
                distances[:, :, self.right_hand_indices]
                .amin(dim=(1, 2, 3))
                .masked_fill(~current_valid.any(dim=1), inf)
            )
            left_distance = torch.minimum(left_distance, left)
            right_distance = torch.minimum(right_distance, right)
        return frame_distance < self.contact_threshold_m, left_distance, right_distance


def format_hoi_question(object_category: str, question: str) -> str:
    return f"Object category: {object_category}\nQuestion: {question}\nAnswer:"


def _first_true_index(values: torch.Tensor, length: int) -> torch.Tensor:
    positions = (
        torch.arange(values.shape[1], device=values.device)
        .unsqueeze(0)
        .expand_as(values)
    )
    return positions.masked_fill(~values, int(length)).amin(dim=1)


def _tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"HOI language batch requires tensor {name}")
    return value


def _strings(batch: Mapping[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise TypeError(f"HOI language batch requires non-empty strings {name}")
    return [str(item) for item in value]
