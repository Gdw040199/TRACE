# Adapted from reference_code/LLaDA/GUIDELINES.md and generate.py for frozen continuous HOI prefixes.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
import warnings

import torch
from torch import nn

from .llada_sampling import sample_with_continuous_prefix
from .llada_training import (
    corrupt_answer_tokens,
    fixed_canvas_loss_weights,
    fixed_eos_canvas,
    masked_diffusion_sft_loss,
)


@dataclass(frozen=True)
class LLaDADenoisingBatch:
    target_ids: torch.Tensor
    noisy_ids: torch.Tensor
    attention_mask: torch.Tensor
    masked_positions: torch.Tensor
    mask_probability: torch.Tensor
    answer_lengths: torch.Tensor
    position_weights: torch.Tensor
    prefix_length: int


class LLaDAContinuousPrefixModel(nn.Module):
    """Local LLaDA loaded through its checkpoint-defined architecture."""

    def __init__(
        self,
        model_path: str | Path,
        max_prompt_tokens: int,
        use_lora: bool,
        lora_rank: int,
        lora_alpha: int,
        lora_dropout: float,
        gradient_checkpointing: bool,
        use_chat_template: bool,
        answer_tokens: int,
        torch_dtype: torch.dtype = torch.bfloat16,
        trailing_eos_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "Install transformers to use the LLaDA language branch"
            ) from error
        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(
                f"Local LLaDA model directory does not exist: {path}"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=True
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError(
                    "LLaDA tokenizer requires either a pad token or an EOS token"
                )
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.answer_tokens = int(answer_tokens)
        if self.answer_tokens < 2:
            raise ValueError("LLaDA answer_tokens must be at least two")
        self.trailing_eos_loss_weight = float(trailing_eos_loss_weight)
        if not 0.0 <= self.trailing_eos_loss_weight <= 1.0:
            raise ValueError("trailing_eos_loss_weight must be in [0, 1]")
        self.use_chat_template = bool(use_chat_template)
        load_options: dict[str, object] = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
            "trust_remote_code": True,
            "output_loading_info": True,
        }
        if find_spec("accelerate") is not None:
            load_options["low_cpu_mem_usage"] = True
        loaded = AutoModel.from_pretrained(str(path), **load_options)
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise RuntimeError(
                "LLaDA loader did not return checkpoint loading information"
            )
        self.model, loading_info = loaded
        _require_exact_checkpoint_loading(loading_info, path)
        self._validate_llada_interface()
        configured_mask_id = getattr(self.model.config, "mask_token_id", None)
        self._mask_token_id = int(
            126336 if configured_mask_id is None else configured_mask_id
        )
        vocabulary_size = int(self.model.get_input_embeddings().num_embeddings)
        if not 0 <= self._mask_token_id < vocabulary_size:
            raise ValueError(
                f"LLaDA mask token id {self._mask_token_id} is outside the vocabulary size {vocabulary_size}"
            )
        self.model.config.mask_token_id = self._mask_token_id
        self.model.config.use_cache = False
        self.use_lora = bool(use_lora)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.activation_checkpointing_enabled = _configure_activation_checkpointing(
            self.model,
            enabled=bool(gradient_checkpointing),
        )
        if self.use_lora:
            self.model = _attach_lora(self.model, lora_rank, lora_alpha, lora_dropout)
        self._adapter_parameter_names = tuple(
            name
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        )
        self._adapters_trainable = bool(self._adapter_parameter_names)
        self.hidden_size = _hidden_size(self._language_model().config)

    def train(self, mode: bool = True) -> "LLaDAContinuousPrefixModel":
        super().train(mode)
        if not self._adapters_trainable:
            self.model.eval()
        return self

    @property
    def mask_token_id(self) -> int:
        return self._mask_token_id

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def trainable_parameters(self) -> list[nn.Parameter]:
        parameters = dict(self.model.named_parameters())
        return [parameters[name] for name in self._adapter_parameter_names]

    def set_adapters_trainable(self, enabled: bool) -> None:
        parameters = dict(self.model.named_parameters())
        for name in self._adapter_parameter_names:
            parameters[name].requires_grad_(enabled)
        self._adapters_trainable = bool(enabled and self._adapter_parameter_names)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.model.named_parameters()
            if name in self._adapter_parameter_names
        }

    def load_adapter_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        trainable = dict(self.model.named_parameters())
        unexpected = set(state).difference(trainable)
        if unexpected:
            raise KeyError(
                f"Unexpected LLaDA adapter parameters: {sorted(unexpected)[:5]}"
            )
        missing = [name for name in self._adapter_parameter_names if name not in state]
        if missing:
            raise KeyError(f"Missing LLaDA adapter parameters: {missing[:5]}")
        with torch.no_grad():
            for name, value in state.items():
                trainable[name].copy_(
                    value.to(device=trainable[name].device, dtype=trainable[name].dtype)
                )

    def forward(
        self,
        prompts: Sequence[str],
        targets: Sequence[str],
        prefix: torch.Tensor | None,
        mask_mode: str = "random",
    ) -> torch.Tensor:
        losses, _ = self.training_losses(prompts, targets, prefix, mask_mode)
        return losses.mean()

    def training_losses(
        self,
        prompts: Sequence[str],
        targets: Sequence[str],
        prefix: torch.Tensor | None,
        mask_mode: str = "random",
    ) -> tuple[torch.Tensor, LLaDADenoisingBatch]:
        input_ids, attention_mask, answer_mask = self._training_inputs(
            prompts, targets, prefix
        )
        noisy_ids, masked, probability, answer_lengths = corrupt_answer_tokens(
            input_ids,
            answer_mask,
            self.mask_token_id,
            mode=mask_mode,
        )
        batch = LLaDADenoisingBatch(
            target_ids=input_ids,
            noisy_ids=noisy_ids,
            attention_mask=attention_mask,
            masked_positions=masked,
            mask_probability=probability,
            answer_lengths=answer_lengths,
            position_weights=fixed_canvas_loss_weights(
                input_ids,
                answer_mask,
                int(self.tokenizer.eos_token_id),
                self.trailing_eos_loss_weight,
            ),
            prefix_length=0 if prefix is None else prefix.shape[1],
        )
        return self.denoising_losses(batch, prefix), batch

    def denoising_losses(
        self,
        batch: LLaDADenoisingBatch,
        prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        prefix = self._validate_prefix(prefix, batch.target_ids.shape[0])
        prefix_length = 0 if prefix is None else prefix.shape[1]
        if prefix_length != batch.prefix_length:
            raise ValueError(
                f"Denoising batch expects prefix length {batch.prefix_length}, got {prefix_length}"
            )
        embedding = self._language_model().get_input_embeddings()
        noisy_embeds = embedding(batch.noisy_ids)
        if prefix is not None:
            noisy_embeds[:, :prefix_length] = prefix.to(
                device=self.device, dtype=noisy_embeds.dtype
            )
        output = self.model(
            input_ids=batch.noisy_ids,
            inputs_embeds=noisy_embeds,
            attention_mask=batch.attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return masked_diffusion_sft_loss(
            output.logits,
            batch.target_ids,
            batch.masked_positions,
            batch.mask_probability,
            batch.answer_lengths,
            batch.position_weights,
            reduction="none",
        )

    @torch.no_grad()
    def generate_answers(
        self,
        prompts: Sequence[str],
        prefix: torch.Tensor | None,
        generation_tokens: int,
        generation_steps: int,
        temperature: float = 0.0,
        cfg_scale: float = 0.0,
    ) -> list[str]:
        if int(generation_tokens) != self.answer_tokens:
            raise ValueError(
                f"Generation canvas ({generation_tokens}) must match training answer_tokens ({self.answer_tokens})"
            )
        prefix = self._validate_prefix(prefix, len(prompts))
        prompt_sequences = self._prompt_sequences(prompts)
        groups: dict[int, list[int]] = {}
        for index, sequence in enumerate(prompt_sequences):
            groups.setdefault(sequence.numel(), []).append(index)
        decoded: list[str | None] = [None] * len(prompts)
        for indices in groups.values():
            prompt_ids = torch.stack([prompt_sequences[index] for index in indices]).to(
                self.device
            )
            prompt_attention_mask = torch.ones_like(prompt_ids)
            group_prefix = None
            if prefix is not None:
                group_prefix = prefix[torch.tensor(indices, device=prefix.device)]
            sampled = sample_with_continuous_prefix(
                self.model,
                prompt_ids,
                group_prefix,
                self.mask_token_id,
                generation_tokens,
                generation_steps,
                temperature,
                cfg_scale,
                prompt_attention_mask,
            )
            for index, tokens in zip(indices, sampled, strict=True):
                decoded[index] = self._decode_answer(tokens)
        if any(item is None for item in decoded):
            raise RuntimeError(
                "LLaDA generation did not produce every requested answer"
            )
        return [str(item) for item in decoded]

    @torch.no_grad()
    def generate_base_answers(
        self,
        prompts: Sequence[str],
        generation_tokens: int,
        generation_steps: int,
        temperature: float = 0.0,
        cfg_scale: float = 0.0,
    ) -> list[str]:
        if not self.use_lora:
            return self.generate_answers(
                prompts,
                None,
                generation_tokens,
                generation_steps,
                temperature,
                cfg_scale,
            )
        disable_adapter = getattr(self.model, "disable_adapter", None)
        if not callable(disable_adapter):
            raise RuntimeError(
                "The configured PEFT model cannot disable its HOI adapter"
            )
        with disable_adapter():
            return self.generate_answers(
                prompts,
                None,
                generation_tokens,
                generation_steps,
                temperature,
                cfg_scale,
            )

    def _training_inputs(
        self,
        prompts: Sequence[str],
        targets: Sequence[str],
        prefix: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(prompts) != len(targets):
            raise ValueError("LLaDA prompts and targets must have equal batch size")
        prefix = self._validate_prefix(prefix, len(prompts))
        prompt_sequences = self._prompt_sequences(prompts)
        target_sequences = self._target_sequences(targets)
        prefix_length = 0 if prefix is None else prefix.shape[1]
        lengths = [
            prefix_length + prompt.numel() + target.numel()
            for prompt, target in zip(prompt_sequences, target_sequences)
        ]
        maximum = max(lengths)
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids = torch.full(
            (len(prompts), maximum), pad_id, device=self.device, dtype=torch.long
        )
        attention_mask = torch.zeros(
            (len(prompts), maximum), device=self.device, dtype=torch.long
        )
        answer_mask = torch.zeros(
            (len(prompts), maximum), device=self.device, dtype=torch.bool
        )
        for index, (prompt, target) in enumerate(
            zip(prompt_sequences, target_sequences)
        ):
            cursor = 0
            if prefix is not None:
                input_ids[index, :prefix_length] = self.mask_token_id
                attention_mask[index, :prefix_length] = 1
                cursor = prefix_length
            prompt = prompt.to(self.device)
            input_ids[index, cursor : cursor + prompt.numel()] = prompt
            attention_mask[index, cursor : cursor + prompt.numel()] = 1
            cursor += prompt.numel()
            target = target.to(self.device)
            input_ids[index, cursor : cursor + target.numel()] = target
            attention_mask[index, cursor : cursor + target.numel()] = 1
            answer_mask[index, cursor : cursor + target.numel()] = True
        return input_ids, attention_mask, answer_mask

    def _prompt_sequences(self, prompts: Sequence[str]) -> list[torch.Tensor]:
        messages = list(prompts)
        add_special_tokens = True
        template = getattr(self.tokenizer, "apply_chat_template", None)
        if (
            self.use_chat_template
            and callable(template)
            and getattr(self.tokenizer, "chat_template", None)
        ):
            messages = [
                template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for prompt in prompts
            ]
            add_special_tokens = False
        encoded = self.tokenizer(
            messages,
            add_special_tokens=add_special_tokens,
            padding=False,
            truncation=True,
            max_length=self.max_prompt_tokens,
        )
        return [torch.tensor(ids, dtype=torch.long) for ids in encoded["input_ids"]]

    def _target_sequences(self, targets: Sequence[str]) -> list[torch.Tensor]:
        eos = self.tokenizer.eos_token_id
        if eos is None:
            raise ValueError("LLaDA fixed answer canvases require an EOS token")
        encoded = self.tokenizer(
            list(targets),
            add_special_tokens=False,
            padding=False,
            truncation=True,
            max_length=self.answer_tokens - 1,
        )
        return fixed_eos_canvas(encoded["input_ids"], int(eos), self.answer_tokens)

    def _decode_answer(self, token_ids: torch.Tensor) -> str:
        eos = self.tokenizer.eos_token_id
        if eos is not None:
            eos_locations = (token_ids == int(eos)).nonzero(as_tuple=False)
            if eos_locations.numel() > 0:
                token_ids = token_ids[: int(eos_locations[0, 0])]
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

    def _validate_prefix(
        self, prefix: torch.Tensor | None, batch_size: int
    ) -> torch.Tensor | None:
        if prefix is None:
            return None
        if (
            prefix.ndim != 3
            or prefix.shape[0] != batch_size
            or prefix.shape[2] != self.hidden_size
        ):
            raise ValueError(
                f"Expected prefix [batch, slots, {self.hidden_size}], got {tuple(prefix.shape)} for batch={batch_size}"
            )
        return prefix.to(self.device)

    def _language_model(self) -> nn.Module:
        if hasattr(self.model, "peft_config"):
            base = self.model.get_base_model()
            if isinstance(base, nn.Module):
                return base
        return self.model

    def _validate_llada_interface(self) -> None:
        required = ("get_input_embeddings",)
        missing = [
            name for name in required if not callable(getattr(self.model, name, None))
        ]
        if missing:
            raise TypeError(
                f"The local checkpoint is not a continuous-prefix-compatible LLaDA model: {missing}"
            )


def _require_exact_checkpoint_loading(loading_info: object, path: Path) -> None:
    if not isinstance(loading_info, Mapping):
        raise TypeError(
            "LLaDA loader returned malformed checkpoint loading information"
        )
    problems = {
        name: values
        for name in ("missing_keys", "unexpected_keys", "mismatched_keys")
        if (values := loading_info.get(name))
    }
    if problems:
        details = ", ".join(
            f"{name}={len(values)}" for name, values in problems.items()
        )
        raise RuntimeError(
            f"LLaDA checkpoint architecture mismatch at {path}: {details}"
        )


def _hidden_size(config: object) -> int:
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(config, "d_model", None)
    if hidden_size is None:
        raise TypeError("The local LLaDA configuration does not declare a hidden size")
    return int(hidden_size)


def _configure_activation_checkpointing(model: nn.Module, enabled: bool) -> bool:
    if not enabled:
        return False
    backbone = getattr(model, "model", None)
    setter = getattr(backbone, "set_activation_checkpointing", None)
    if callable(setter):
        setter("whole_layer")
        return True
    warnings.warn(
        "The selected LLaDA checkpoint does not expose activation checkpointing",
        stacklevel=2,
    )
    return False


def _attach_lora(model: nn.Module, rank: int, alpha: int, dropout: float) -> nn.Module:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:
        raise ImportError("Install peft to enable LLaDA LoRA fine-tuning") from error
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(rank),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "attn_out",
            "ff_proj",
            "up_proj",
            "ff_out",
        ),
        bias="none",
    )
    return get_peft_model(model, config)
