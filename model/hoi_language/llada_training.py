# Adapted from reference_code/LLaDA/GUIDELINES.md for conditional masked-diffusion SFT.
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def corrupt_answer_tokens(
    input_ids: torch.Tensor,
    answer_mask: torch.Tensor,
    mask_token_id: int,
    mode: str = "random",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask a random non-empty subset or the complete answer canvas."""
    if input_ids.ndim != 2 or answer_mask.shape != input_ids.shape:
        raise ValueError(
            "input_ids and answer_mask must have matching [batch, length] shapes"
        )
    answer_mask = answer_mask.bool()
    answer_lengths = answer_mask.sum(dim=1)
    if bool((answer_lengths < 1).any()):
        raise ValueError(
            "Every LLaDA training sample must contain at least one answer token"
        )
    if mode == "full":
        counts = answer_lengths
        masked = answer_mask
    elif mode == "random":
        counts = (
            torch.floor(
                torch.rand_like(answer_lengths, dtype=torch.float32) * answer_lengths
            ).long()
            + 1
        )
        scores = torch.rand(input_ids.shape, device=input_ids.device)
        scores = scores.masked_fill(~answer_mask, 2.0)
        ranks = scores.argsort(dim=1).argsort(dim=1)
        masked = answer_mask & (ranks < counts.unsqueeze(1))
    else:
        raise ValueError(f"Unsupported LLaDA corruption mode: {mode}")
    mask_probability = (
        counts.to(torch.float32) / answer_lengths.to(torch.float32)
    ).unsqueeze(1)
    noisy_ids = torch.where(
        masked, input_ids.new_full((), int(mask_token_id)), input_ids
    )
    return noisy_ids, masked, mask_probability, answer_lengths


def masked_diffusion_sft_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    masked_positions: torch.Tensor,
    mask_probability: torch.Tensor,
    answer_lengths: torch.Tensor,
    position_weights: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute the answer-only LLaDA objective with its importance correction."""
    if (
        logits.shape[:2] != target_ids.shape
        or masked_positions.shape != target_ids.shape
    ):
        raise ValueError(
            "LLaDA logits, targets, and mask positions must share batch and sequence dimensions"
        )
    if mask_probability.shape != (target_ids.shape[0], 1) or answer_lengths.shape != (
        target_ids.shape[0],
    ):
        raise ValueError("Invalid LLaDA mask probabilities or answer lengths")
    if position_weights is None:
        position_weights = torch.ones_like(target_ids, dtype=logits.dtype)
    if position_weights.shape != target_ids.shape:
        raise ValueError("LLaDA position weights must match target token positions")
    if not bool(masked_positions.any()):
        raise RuntimeError("LLaDA corruption did not mask any answer token")
    token_loss = F.cross_entropy(
        logits[masked_positions], target_ids[masked_positions], reduction="none"
    )
    rows = masked_positions.nonzero(as_tuple=False)[:, 0]
    masked_weights = position_weights[masked_positions].to(token_loss.dtype)
    answer_weights = position_weights.sum(dim=1).clamp_min(1e-6)
    normalizers = mask_probability[rows, 0] * answer_weights[rows]
    sample_loss = torch.zeros(
        target_ids.shape[0], device=logits.device, dtype=token_loss.dtype
    )
    sample_loss.scatter_add_(
        0,
        rows,
        token_loss * masked_weights / normalizers.to(token_loss.dtype),
    )
    if reduction == "none":
        return sample_loss
    if reduction == "mean":
        return sample_loss.mean()
    raise ValueError(f"Unsupported masked diffusion loss reduction: {reduction}")


def fixed_eos_canvas(
    token_ids: Sequence[Sequence[int]],
    eos_token_id: int,
    answer_tokens: int,
) -> list[torch.Tensor]:
    if answer_tokens < 2:
        raise ValueError("LLaDA answer canvas must reserve content and EOS positions")
    canvases = []
    for values in token_ids:
        content = list(values)[: answer_tokens - 1]
        content.extend([int(eos_token_id)] * (answer_tokens - len(content)))
        canvases.append(torch.tensor(content, dtype=torch.long))
    return canvases


def fixed_canvas_loss_weights(
    target_ids: torch.Tensor,
    answer_mask: torch.Tensor,
    eos_token_id: int,
    trailing_eos_weight: float,
) -> torch.Tensor:
    if target_ids.shape != answer_mask.shape:
        raise ValueError("LLaDA targets and answer mask must have matching shapes")
    if not 0.0 <= trailing_eos_weight <= 1.0:
        raise ValueError("trailing_eos_weight must be in [0, 1]")
    eos = answer_mask.bool() & target_ids.eq(int(eos_token_id))
    if bool((~eos.any(dim=1)).any()):
        raise ValueError("Every fixed answer canvas must contain an EOS token")
    trailing = eos & (eos.cumsum(dim=1) > 1)
    weights = answer_mask.to(torch.float32)
    return weights.masked_fill(trailing, float(trailing_eos_weight))
