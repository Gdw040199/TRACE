# Adapted from reference_code/LLaDA/generate.py for continuous HOI prefix conditioning.
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def sample_with_continuous_prefix(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    prefix: torch.Tensor | None,
    mask_token_id: int,
    generation_tokens: int,
    generation_steps: int,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    prompt_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Denoise answer tokens while treating a continuous prefix and prompt as observed."""
    if prompt_ids.ndim != 2:
        raise ValueError(f"Expected prompt_ids [batch, length], got {tuple(prompt_ids.shape)}")
    if generation_tokens < 1 or generation_steps < 1:
        raise ValueError("LLaDA generation requires positive token and step counts")
    if prefix is not None and (prefix.ndim != 3 or prefix.shape[0] != prompt_ids.shape[0]):
        raise ValueError("Continuous LLaDA prefix must have shape [batch, slots, hidden]")
    if prompt_attention_mask is not None and prompt_attention_mask.shape != prompt_ids.shape:
        raise ValueError("LLaDA prompt attention mask must match prompt token shape")
    embedding = model.get_input_embeddings()
    prefix_length = 0 if prefix is None else prefix.shape[1]
    batch_size, prompt_length = prompt_ids.shape
    known_length = prefix_length + prompt_length
    total_length = known_length + generation_tokens
    device = prompt_ids.device
    x = torch.full((batch_size, total_length), int(mask_token_id), dtype=torch.long, device=device)
    x[:, prefix_length:known_length] = prompt_ids
    attention_mask = torch.ones_like(x)
    if prompt_attention_mask is not None:
        attention_mask[:, prefix_length:known_length] = prompt_attention_mask.to(
            device=device,
            dtype=attention_mask.dtype,
        )
    prompt_embeddings = embedding(prompt_ids)
    transfer_counts = _transfer_counts(generation_tokens, generation_steps)
    for count in transfer_counts:
        masked = x[:, known_length:] == int(mask_token_id)
        if not bool(masked.any()):
            break
        logits = _conditioned_logits(
            model,
            x,
            prefix,
            prompt_embeddings,
            known_length,
            attention_mask,
            mask_token_id,
            cfg_scale,
        )
        candidates, confidence = _candidates_and_confidence(logits, temperature)
        full_masked = torch.zeros_like(x, dtype=torch.bool)
        full_masked[:, known_length:] = masked
        confidence = confidence.masked_fill(~full_masked, -torch.inf)
        transfer = torch.zeros_like(full_masked)
        for row in range(batch_size):
            available = int(full_masked[row].sum())
            chosen = min(int(count), available)
            if chosen > 0:
                positions = torch.topk(confidence[row], k=chosen).indices
                transfer[row, positions] = True
        x[transfer] = candidates[transfer]
    if bool((x[:, known_length:] == int(mask_token_id)).any()):
        raise RuntimeError("LLaDA sampling ended with unresolved mask tokens")
    return x[:, known_length:]


def _transfer_counts(length: int, steps: int) -> list[int]:
    steps = min(int(steps), int(length))
    base, remainder = divmod(int(length), steps)
    return [base + int(index < remainder) for index in range(steps)]


def _conditioned_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    prefix: torch.Tensor | None,
    prompt_embeddings: torch.Tensor,
    known_length: int,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    cfg_scale: float,
) -> torch.Tensor:
    if cfg_scale > 0.0:
        doubled_ids = torch.cat((input_ids, input_ids), dim=0)
        doubled_attention = torch.cat((attention_mask, attention_mask), dim=0)
        conditioned = torch.cat(
            (
                torch.ones(input_ids.shape[0], device=input_ids.device, dtype=torch.bool),
                torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.bool),
            )
        )
        embeddings = _build_inputs_embeds(
            model,
            doubled_ids,
            prefix,
            prompt_embeddings,
            known_length,
            mask_token_id,
            conditioned,
        )
        logits = model(
            input_ids=doubled_ids,
            inputs_embeds=embeddings,
            attention_mask=doubled_attention,
            use_cache=False,
            return_dict=True,
        ).logits
        conditional, unconditional = logits.chunk(2, dim=0)
        return unconditional + (float(cfg_scale) + 1.0) * (conditional - unconditional)
    embeddings = _build_inputs_embeds(
        model,
        input_ids,
        prefix,
        prompt_embeddings,
        known_length,
        mask_token_id,
        torch.ones(input_ids.shape[0], device=input_ids.device, dtype=torch.bool),
    )
    return model(
        input_ids=input_ids,
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    ).logits


def _build_inputs_embeds(
    model: nn.Module,
    input_ids: torch.Tensor,
    prefix: torch.Tensor | None,
    prompt_embeddings: torch.Tensor,
    known_length: int,
    mask_token_id: int,
    conditioned: torch.Tensor,
) -> torch.Tensor:
    embedding = model.get_input_embeddings()
    embeddings = embedding(input_ids)
    base_batch = prompt_embeddings.shape[0]
    if input_ids.shape[0] != conditioned.shape[0]:
        raise ValueError("LLaDA conditional batch bookkeeping is inconsistent")
    repeated_prompt = prompt_embeddings.repeat(input_ids.shape[0] // base_batch, 1, 1)
    mask_embedding = embedding(torch.full((1,), int(mask_token_id), device=input_ids.device)).reshape(1, 1, -1)
    unconditioned = ~conditioned
    if bool(unconditioned.any()):
        embeddings[unconditioned, :known_length] = mask_embedding
    if bool(conditioned.any()):
        if prefix is not None:
            repeated_prefix = prefix.repeat(input_ids.shape[0] // base_batch, 1, 1).to(dtype=embeddings.dtype)
            embeddings[conditioned, : prefix.shape[1]] = repeated_prefix[conditioned]
        start = 0 if prefix is None else prefix.shape[1]
        embeddings[conditioned, start:known_length] = repeated_prompt[conditioned].to(dtype=embeddings.dtype)
    return embeddings


def _candidates_and_confidence(logits: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature > 0.0:
        noise = torch.rand_like(logits, dtype=torch.float64)
        scores = logits.to(torch.float64).exp() / (-torch.log(noise)).pow(float(temperature))
    else:
        scores = logits
    candidates = scores.argmax(dim=-1)
    probabilities = F.softmax(logits.float(), dim=-1)
    confidence = probabilities.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
    return candidates, confidence
