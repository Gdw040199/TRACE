# Adapted from MotionGPT3's frozen-motion training split and the project's direct flow trainer.
from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
import traceback

import torch
from torch import nn
from tqdm.auto import tqdm

from evaluation.hoi_text_metrics import UnifiedHOITextEvaluator
from model.hoi_language.tasks import HOILanguageTaskFactory, format_hoi_question
from model.hoi_language.unified import UnifiedHOILanguageModel
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.temporal import latent_lengths
from train.online_latents import StreamLatentNormalizer, encode_posterior_means


class UnifiedHOILanguageTrainer:
    """Train only the HOI-language bridge and optional LLaDA LoRA adapters."""

    def __init__(
        self,
        model: UnifiedHOILanguageModel,
        vae: SplitTemporalVAE,
        normalizer: StreamLatentNormalizer,
        task_factory: HOILanguageTaskFactory,
        output_dir: str | Path,
        bridge_learning_rate: float,
        language_learning_rate: float,
        weight_decay: float,
        grad_clip: float,
        gradient_accumulation: int,
        progress_every_batches: int,
        device: str,
        amp: bool,
        amp_dtype: str,
        lr_warmup_fraction: float,
        lr_min_ratio: float,
        caption_evaluator: UnifiedHOITextEvaluator | None = None,
        caption_loader: Iterable[Mapping[str, object]] | None = None,
        validation_every_epochs: int = 1,
        evaluation_every_epochs: int = 0,
        checkpoint_every_epochs: int = 1,
        alignment_epochs: int = 0,
        caption_full_mask_probability: float = 0.0,
        grounding_weight: float = 0.0,
        grounding_margin: float = 0.0,
        caption_only_training: bool = False,
    ) -> None:
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else device
        )
        self.model = model.to(self.device)
        self.vae = vae.to(self.device).eval()
        for parameter in self.vae.parameters():
            parameter.requires_grad_(False)
        self.normalizer = normalizer
        self.task_factory = task_factory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = self._build_optimizer(
            bridge_learning_rate, language_learning_rate, weight_decay
        )
        self.base_learning_rates = [
            float(group["lr"]) for group in self.optimizer.param_groups
        ]
        self.grad_clip = float(grad_clip)
        self.gradient_accumulation = max(int(gradient_accumulation), 1)
        self.progress_every_batches = max(int(progress_every_batches), 1)
        self.amp_enabled = bool(amp) and self.device.type == "cuda"
        self.amp_dtype = _amp_dtype(amp_dtype)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.amp_enabled and self.amp_dtype == torch.float16,
        )
        self.lr_warmup_fraction = float(lr_warmup_fraction)
        self.lr_min_ratio = float(lr_min_ratio)
        self.caption_evaluator = caption_evaluator
        self.caption_loader = caption_loader
        self.validation_every_epochs = int(validation_every_epochs)
        self.evaluation_every_epochs = int(evaluation_every_epochs)
        self.checkpoint_every_epochs = int(checkpoint_every_epochs)
        self.alignment_epochs = max(int(alignment_epochs), 0)
        self.caption_full_mask_probability = float(caption_full_mask_probability)
        if not 0.0 <= self.caption_full_mask_probability <= 1.0:
            raise ValueError("caption_full_mask_probability must be in [0, 1]")
        self.grounding_weight = float(grounding_weight)
        self.grounding_margin = float(grounding_margin)
        self.caption_only_training = bool(caption_only_training)
        self.best_validation = float("inf")
        self.best_m2t = float("-inf")
        self.best_grounded_m2t = float("-inf")
        self.global_step = 0
        self.start_epoch = 1
        self.total_training_steps = 1

    def fit(
        self,
        train_loader: Iterable[Mapping[str, object]],
        validation_loader: Iterable[Mapping[str, object]],
        epochs: int,
    ) -> None:
        self.total_training_steps = max(
            math.ceil(len(train_loader) / self.gradient_accumulation) * epochs, 1
        )
        history_path = self.output_dir / "history.jsonl"
        for epoch in range(self.start_epoch, epochs + 1):
            stage = self._configure_training_stage(epoch)
            train_metrics = self._run_epoch(
                train_loader,
                epoch,
                training=True,
                label=f"unified-{stage} {epoch}/{epochs}",
                force_task=(
                    "caption"
                    if stage == "alignment" or self.caption_only_training
                    else None
                ),
            )
            validation_metrics = None
            if self._scheduled(epoch, self.validation_every_epochs, epochs):
                random_validation = self._run_epoch(
                    validation_loader,
                    epoch,
                    training=False,
                    label=f"unified-val-random {epoch}/{epochs}",
                    force_task="caption",
                    mask_mode="random",
                )
                full_validation = self._run_epoch(
                    validation_loader,
                    epoch,
                    training=False,
                    label=f"unified-val-full {epoch}/{epochs}",
                    force_task="caption",
                    mask_mode="full",
                )
                validation_metrics = dict(random_validation)
                validation_metrics["all_mask_loss"] = full_validation["denoising"]
            improved_validation = (
                validation_metrics is not None
                and validation_metrics["all_mask_loss"] < self.best_validation
            )
            if improved_validation:
                self.best_validation = validation_metrics["all_mask_loss"]
            pre_evaluation = dict(validation_metrics or train_metrics)
            if improved_validation:
                self._save_checkpoint(
                    "best_caption.pt", epoch, pre_evaluation, inference_only=True
                )
            if self._scheduled(epoch, self.checkpoint_every_epochs, epochs):
                self._save_checkpoint(
                    "latest.pt", epoch, pre_evaluation, inference_only=False
                )
            caption_metrics = None
            caption_records: list[dict[str, object]] = []
            if self._scheduled(epoch, self.evaluation_every_epochs, epochs):
                try:
                    if self.caption_evaluator is None or self.caption_loader is None:
                        raise RuntimeError(
                            "Caption evaluation was scheduled without evaluator and loader"
                        )
                    (
                        caption_metrics,
                        caption_records,
                    ) = self.caption_evaluator.evaluate_captions(self.caption_loader)
                    self._write_records("caption", epoch, caption_records)
                except Exception:
                    self._write_evaluation_failure("caption", epoch)
                    raise
            improved_m2t = (
                caption_metrics is not None
                and caption_metrics["light_m2t_r_precision_top3"] > self.best_m2t
            )
            improved_grounded = (
                caption_metrics is not None
                and caption_metrics["light_m2t_same_object_r_precision_top3"]
                > self.best_grounded_m2t
            )
            if improved_m2t:
                self.best_m2t = caption_metrics["light_m2t_r_precision_top3"]
            if improved_grounded:
                self.best_grounded_m2t = caption_metrics[
                    "light_m2t_same_object_r_precision_top3"
                ]
            merged = dict(validation_metrics or train_metrics)
            if caption_metrics is not None:
                merged.update(caption_metrics)
            if improved_m2t:
                self._save_checkpoint("best_m2t.pt", epoch, merged, inference_only=True)
            if improved_grounded:
                self._save_checkpoint(
                    "best_grounded_m2t.pt", epoch, merged, inference_only=True
                )
            with history_path.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "stage": stage,
                            "step": self.global_step,
                            "train": train_metrics,
                            "validation": validation_metrics,
                            "caption_generation": caption_metrics,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            print(
                self._format(
                    epoch,
                    epochs,
                    stage,
                    train_metrics,
                    validation_metrics,
                    caption_metrics,
                ),
                flush=True,
            )

    def load_checkpoint(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("training_mode") != "unified_hoi_language_v3":
            raise ValueError(
                "This checkpoint predates the caption-grounded v3 training protocol"
            )
        saved_answer_tokens = payload.get("answer_tokens")
        configured_answer_tokens = getattr(self.model.language, "answer_tokens", None)
        if saved_answer_tokens is not None and configured_answer_tokens != int(
            saved_answer_tokens
        ):
            raise ValueError(
                f"Checkpoint answer canvas is {saved_answer_tokens}, configured model uses {configured_answer_tokens}"
            )
        if payload.get("checkpoint_type") == "inference" or "optimizer" not in payload:
            raise ValueError("Inference-only checkpoints cannot resume; use latest.pt")
        bridge = payload.get("bridge")
        adapters = payload.get("language_adapter")
        if not isinstance(bridge, Mapping) or not isinstance(adapters, dict):
            raise ValueError(
                "Unified checkpoint is missing bridge or language adapter state"
            )
        self.model.load_bridge_state_dict(bridge)
        self.model.language.load_adapter_state_dict(adapters)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        self.best_validation = float(payload.get("best_validation", float("inf")))
        self.best_m2t = float(payload.get("best_m2t", float("-inf")))
        self.best_grounded_m2t = float(payload.get("best_grounded_m2t", float("-inf")))
        self.global_step = int(payload.get("global_step", 0))
        self.start_epoch = int(payload["epoch"]) + 1

    def _run_epoch(
        self,
        loader: Iterable[Mapping[str, object]],
        epoch: int,
        training: bool,
        label: str,
        force_task: str | None = None,
        mask_mode: str | None = None,
    ) -> dict[str, float]:
        self.model.train(training)
        self.vae.eval()
        if training and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        totals: dict[str, torch.Tensor] = {}
        task_counts: dict[str, int] = {}
        full_mask_samples = 0
        grounded_samples = 0
        samples = 0
        pending = 0
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            progress = tqdm(
                loader,
                desc=label,
                unit="batch",
                dynamic_ncols=True,
                leave=False,
                mininterval=1.0,
            )
            for batch_index, batch in enumerate(progress, start=1):
                latents, stream_lengths = self._latents(batch)
                instructions = self.task_factory.build(
                    _geometry_task_batch(batch, self.device),
                    epoch=epoch,
                    global_step=self.global_step * self.gradient_accumulation + pending,
                    force_task=force_task,
                )
                prompts = [
                    format_hoi_question(item.object_category, item.prompt)
                    for item in instructions
                ]
                targets = [item.answer for item in instructions]
                task = instructions[0].task
                current_mask_mode = mask_mode or self._training_mask_mode(
                    task, training
                )
                negative_indices = None
                negative_valid = None
                if training and task == "caption" and self.grounding_weight > 0.0:
                    negative_indices, negative_valid = _same_category_derangement(
                        [item.object_category for item in instructions],
                        self.device,
                    )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    objective = self.model.training_objective(
                        latents,
                        stream_lengths,
                        prompts,
                        targets,
                        current_mask_mode,
                        negative_indices,
                        negative_valid,
                        self.grounding_margin,
                        self.grounding_weight,
                    )
                    loss = objective["total"]
                batch_size = len(instructions)
                if training:
                    self.scaler.scale(loss / self.gradient_accumulation).backward()
                    pending += 1
                    if pending == self.gradient_accumulation:
                        self._optimizer_step()
                        pending = 0
                for name, value in objective.items():
                    if name not in totals:
                        totals[name] = torch.zeros(
                            (), device=self.device, dtype=torch.float32
                        )
                    totals[name].add_(value.detach().float() * batch_size)
                full_mask_samples += int(current_mask_mode == "full") * batch_size
                if negative_valid is not None:
                    grounded_samples += int(negative_valid.sum().item())
                for instruction in instructions:
                    task_counts[instruction.task] = (
                        task_counts.get(instruction.task, 0) + 1
                    )
                samples += batch_size
                if batch_index % self.progress_every_batches == 0:
                    if not bool(torch.isfinite(loss.detach())):
                        raise RuntimeError(
                            "Unified HOI-language loss became non-finite"
                        )
                    progress.set_postfix(
                        loss=f"{loss.detach().float().item():.4f}",
                        task=task,
                        mask=current_mask_mode,
                    )
        if training and pending:
            self._optimizer_step(
                gradient_correction=self.gradient_accumulation / pending
            )
        if samples == 0:
            raise RuntimeError("Unified HOI-language loader produced no batches")
        if not totals or not all(
            bool(torch.isfinite(value)) for value in totals.values()
        ):
            raise RuntimeError("Unified HOI-language epoch loss became non-finite")
        metrics = {
            name: float((value / samples).item()) for name, value in totals.items()
        }
        metrics["loss"] = metrics.pop("total")
        metrics["full_mask_fraction"] = full_mask_samples / samples
        metrics["grounded_sample_fraction"] = grounded_samples / samples
        metrics.update(
            {
                f"task_{task}_fraction": count / samples
                for task, count in task_counts.items()
            }
        )
        if training:
            metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
            if self.device.type == "cuda":
                metrics["gpu_peak_gib"] = (
                    torch.cuda.max_memory_allocated(self.device) / 1024**3
                )
                metrics["gpu_peak_reserved_gib"] = (
                    torch.cuda.max_memory_reserved(self.device) / 1024**3
                )
        return metrics

    def _configure_training_stage(self, epoch: int) -> str:
        if epoch <= self.alignment_epochs:
            stage = "alignment"
        else:
            stage = "caption-lora" if self.caption_only_training else "unified"
        setter = getattr(self.model.language, "set_adapters_trainable", None)
        if callable(setter):
            setter(stage != "alignment")
        return stage

    def _training_mask_mode(self, task: str, training: bool) -> str:
        if (
            not training
            or task != "caption"
            or self.caption_full_mask_probability <= 0.0
        ):
            return "random"
        return (
            "full"
            if torch.rand((), device=self.device).item()
            < self.caption_full_mask_probability
            else "random"
        )

    def _latents(
        self, batch: Mapping[str, object]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        motion = _required_tensor(batch, "motion").to(self.device, non_blocking=True)
        lengths = (
            _required_tensor(batch, "lengths").to(self.device, non_blocking=True).long()
        )
        latents = encode_posterior_means(
            self.vae, motion, self.amp_dtype if self.amp_enabled else None
        )
        return self.normalizer.normalize(latents), latent_lengths(
            lengths, self.vae.downsample_levels
        )

    def _optimizer_step(self, gradient_correction: float = 1.0) -> None:
        self._update_learning_rate()
        self.scaler.unscale_(self.optimizer)
        if gradient_correction != 1.0:
            for parameter in self._trainable_parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(gradient_correction)
        nn.utils.clip_grad_norm_(self._trainable_parameters(), self.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1

    def _build_optimizer(
        self,
        bridge_learning_rate: float,
        language_learning_rate: float,
        weight_decay: float,
    ) -> torch.optim.Optimizer:
        groups = self.model.trainable_groups()
        parameter_groups = []
        if groups["bridge"]:
            parameter_groups.append(
                {
                    "params": groups["bridge"],
                    "lr": float(bridge_learning_rate),
                    "name": "bridge",
                }
            )
        if groups["language"]:
            parameter_groups.append(
                {
                    "params": groups["language"],
                    "lr": float(language_learning_rate),
                    "name": "language",
                }
            )
        if not parameter_groups:
            raise ValueError(
                "Unified HOI-language model has no trainable bridge or LLaDA adapter parameters"
            )
        options: dict[str, object] = {"weight_decay": float(weight_decay)}
        if self.device.type == "cuda":
            options["fused"] = True
        try:
            return torch.optim.AdamW(parameter_groups, **options)
        except (RuntimeError, TypeError):
            options.pop("fused", None)
            return torch.optim.AdamW(parameter_groups, **options)

    def _trainable_parameters(self) -> list[nn.Parameter]:
        return [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        ]

    def _update_learning_rate(self) -> None:
        step = min(self.global_step + 1, self.total_training_steps)
        warmup_steps = round(self.lr_warmup_fraction * self.total_training_steps)
        if warmup_steps > 0 and step <= warmup_steps:
            scale = step / warmup_steps
        else:
            decay_steps = max(self.total_training_steps - warmup_steps, 1)
            progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
            scale = self.lr_min_ratio + 0.5 * (1.0 - self.lr_min_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        for base, group in zip(
            self.base_learning_rates, self.optimizer.param_groups, strict=True
        ):
            group["lr"] = base * scale

    @staticmethod
    def _scheduled(epoch: int, frequency: int, epochs: int) -> bool:
        return frequency > 0 and (epoch % frequency == 0 or epoch == epochs)

    def _save_checkpoint(
        self,
        filename: str,
        epoch: int,
        metrics: Mapping[str, float],
        inference_only: bool,
    ) -> None:
        payload: dict[str, object] = {
            "training_mode": "unified_hoi_language_v3",
            "checkpoint_type": "inference" if inference_only else "resume",
            "epoch": epoch,
            "global_step": self.global_step,
            "best_validation": self.best_validation,
            "best_m2t": self.best_m2t,
            "best_grounded_m2t": self.best_grounded_m2t,
            "answer_tokens": getattr(self.model.language, "answer_tokens", None),
            "caption_only_training": self.caption_only_training,
            "trailing_eos_loss_weight": getattr(
                self.model.language,
                "trailing_eos_loss_weight",
                None,
            ),
            "metrics": dict(metrics),
            "bridge": self.model.bridge_state_dict(),
            "language_adapter": self.model.language.adapter_state_dict(),
        }
        if not inference_only:
            payload["optimizer"] = self.optimizer.state_dict()
            payload["scaler"] = self.scaler.state_dict()
        destination = self.output_dir / filename
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            torch.save(payload, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_records(
        self, name: str, epoch: int, records: list[dict[str, object]]
    ) -> None:
        directory = self.output_dir / "evaluations"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}_epoch_{epoch:04d}.jsonl"
        with path.open("w") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _write_evaluation_failure(self, name: str, epoch: int) -> None:
        directory = self.output_dir / "evaluations"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}_epoch_{epoch:04d}_error.txt"
        path.write_text(traceback.format_exc())

    def _format(
        self,
        epoch: int,
        epochs: int,
        stage: str,
        train: Mapping[str, float],
        validation: Mapping[str, float] | None,
        caption: Mapping[str, float] | None,
    ) -> str:
        message = (
            f"epoch={epoch:04d}/{epochs:04d} {stage} | tr loss={train['loss']:.5f} "
            f"D/G={train['denoising']:.5f}/{train['grounding']:.5f} "
            f"gap={train['grounding_gap']:.4f} full={train['full_mask_fraction']:.2f} "
            f"gnd={train['grounded_sample_fraction']:.2f} "
            f"lr={train['learning_rate']:.2e}"
        )
        if "gpu_peak_gib" in train:
            message += f" VRAM={train['gpu_peak_gib']:.1f}/{train.get('gpu_peak_reserved_gib', 0.0):.1f}GiB"
        if validation is not None:
            message += f" | va random/full={validation['loss']:.5f}/{validation['all_mask_loss']:.5f}"
        if caption is not None:
            message += (
                f" | M2T R@1/2/3={caption['light_m2t_r_precision_top1']:.4f}/"
                f"{caption['light_m2t_r_precision_top2']:.4f}/"
                f"{caption['light_m2t_r_precision_top3']:.4f} "
                f"empty={caption.get('text_empty_rate', 0.0):.3f}"
            )
        return message


def _same_category_derangement(
    categories: list[str], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.arange(len(categories), device=device)
    valid = torch.zeros(len(categories), device=device, dtype=torch.bool)
    groups: dict[str, list[int]] = {}
    for index, category in enumerate(categories):
        groups.setdefault(category, []).append(index)
    for group in groups.values():
        if len(group) < 2:
            continue
        source = torch.tensor(group, device=device)
        indices[source] = source.roll(1)
        valid[source] = True
    return indices, valid


def _geometry_task_batch(
    batch: Mapping[str, object], device: torch.device
) -> dict[str, object]:
    task_batch: dict[str, object] = {
        "motion_raw": _required_tensor(batch, "motion_raw").to(
            device, non_blocking=True
        ),
        "lengths": _required_tensor(batch, "lengths")
        .to(device, non_blocking=True)
        .long(),
        "captions": _required_strings(batch, "captions"),
        "sequence_names": _required_strings(batch, "sequence_names"),
    }
    object_points = batch.get("object_points")
    if object_points is not None:
        if not isinstance(object_points, torch.Tensor):
            raise TypeError("HOI geometric QA requires tensor object_points")
        task_batch["object_points"] = object_points.to(device, non_blocking=True)
    return task_batch


def _required_tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Unified HOI-language batch requires tensor {name}")
    return value


def _required_strings(batch: Mapping[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise TypeError(f"Unified HOI-language batch requires non-empty strings {name}")
    return [str(item) for item in value]


def _amp_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError("amp_dtype must be bf16 or fp16")
