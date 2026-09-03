# Adapted from MotionHiFlow's direct latent flow training loop.
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

import torch
from torch import nn
from tqdm.auto import tqdm

from model.hoi_flow import (
    ANY_STREAM_TASKS,
    HOIConditionEncoder,
    STREAMS,
    AnyStreamTaskSampler,
    build_any_stream_path,
)
from model.hoi_flow.flow_matching import interpolate, summed_stream_flow_mse
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.temporal import latent_lengths
from train.endpoint_geometry import EndpointGeometryLoss
from train.online_latents import StreamLatentNormalizer, encode_posterior_means


BEST_CHECKPOINT_FILENAMES = (
    "best.pt",
    "best_joint.pt",
    "best_fid.pt",
    "best_r_precision.pt",
    "best_contact.pt",
)


class GenerationEvaluator(Protocol):
    def evaluate(
        self, loader: Iterable[Mapping[str, object]], seed: int
    ) -> dict[str, float]:
        ...

    def render_samples(
        self,
        loader: Iterable[Mapping[str, object]],
        renderer: object,
        output_dir: str | Path,
        count: int,
        max_frames: int,
        seed: int,
    ) -> list[Path]:
        ...


class DirectCouplingFlowTrainer:
    def __init__(
        self,
        model: nn.Module,
        condition_encoder: HOIConditionEncoder,
        vae: SplitTemporalVAE,
        normalizer: StreamLatentNormalizer,
        output_dir: str | Path,
        learning_rate: float,
        weight_decay: float,
        grad_clip: float,
        device: str,
        amp: bool,
        amp_dtype: str,
        condition_drop_probability: float,
        routing_balance_weight: float,
        lr_warmup_fraction: float = 0.0,
        lr_min_ratio: float = 1.0,
        endpoint_geometry: EndpointGeometryLoss | None = None,
        generation_evaluator: GenerationEvaluator | None = None,
        generation_loader: Iterable[Mapping[str, object]] | None = None,
        validation_every_epochs: int = 50,
        checkpoint_every_epochs: int = 10,
        generation_every_epochs: int = 0,
        r_precision_selection: str = "top3",
        render_every_epochs: int = 0,
        render_samples: int = 4,
        render_max_frames: int = 120,
        video_renderer: object | None = None,
        generation_seed: int = 2026,
        task_sampler: AnyStreamTaskSampler | None = None,
        training_mode: str = "direct_joint_flow",
        backbone_learning_rate_ratio: float = 1.0,
        warm_start_freeze_fraction: float = 0.0,
        initialization_checkpoint: str | None = None,
    ) -> None:
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else device
        )
        self.model = model.to(self.device)
        self.condition_encoder = condition_encoder.to(self.device)
        self.vae = vae.to(self.device).eval()
        for parameter in self.vae.parameters():
            parameter.requires_grad_(False)
        self.normalizer = normalizer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if training_mode not in {"direct_joint_flow", "any_stream_joint_flow"}:
            raise ValueError(
                f"Unsupported coupling-flow training mode: {training_mode}"
            )
        if (task_sampler is None) != (training_mode == "direct_joint_flow"):
            raise ValueError(
                "Any-Stream training mode and task sampler must be enabled together"
            )
        self.training_mode = training_mode
        self.task_sampler = task_sampler
        if not 0.0 < backbone_learning_rate_ratio <= 1.0:
            raise ValueError("backbone_learning_rate_ratio must be in (0, 1]")
        if not 0.0 <= warm_start_freeze_fraction < 1.0:
            raise ValueError("warm_start_freeze_fraction must be in [0, 1)")
        self.backbone_learning_rate_ratio = float(backbone_learning_rate_ratio)
        self.warm_start_freeze_fraction = float(warm_start_freeze_fraction)
        self.initialization_checkpoint = initialization_checkpoint
        adaptation_names = set(
            getattr(self.model, "any_stream_parameter_names", lambda: ())()
        )
        self._adaptation_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name in adaptation_names
        ]
        self._backbone_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if name not in adaptation_names
        ]
        self._condition_parameters = [
            parameter
            for parameter in self.condition_encoder.parameters()
            if parameter.requires_grad
        ]
        parameter_groups: list[dict[str, object]] = []
        if self.task_sampler is None:
            parameter_groups.append(
                {
                    "params": [
                        *self._backbone_parameters,
                        *self._condition_parameters,
                    ],
                    "lr": learning_rate,
                }
            )
        else:
            if self._adaptation_parameters:
                parameter_groups.append(
                    {"params": self._adaptation_parameters, "lr": learning_rate}
                )
            if self._backbone_parameters:
                parameter_groups.append(
                    {
                        "params": self._backbone_parameters,
                        "lr": learning_rate * self.backbone_learning_rate_ratio,
                    }
                )
            if self._condition_parameters:
                parameter_groups.append(
                    {
                        "params": self._condition_parameters,
                        "lr": learning_rate * self.backbone_learning_rate_ratio,
                    }
                )
        self.optimizer = torch.optim.AdamW(
            parameter_groups,
            weight_decay=weight_decay,
        )
        self.base_learning_rates = [
            float(group["lr"]) for group in self.optimizer.param_groups
        ]
        self._backbone_frozen: bool | None = None
        self.lr_warmup_fraction = lr_warmup_fraction
        self.lr_min_ratio = lr_min_ratio
        self.total_training_steps = 1
        self.grad_clip = grad_clip
        self.amp_enabled = amp and self.device.type == "cuda"
        self.amp_dtype = _resolve_amp_dtype(amp_dtype)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled and self.amp_dtype == torch.float16
        )
        self.condition_drop_probability = condition_drop_probability
        self.routing_balance_weight = routing_balance_weight
        self.endpoint_geometry = endpoint_geometry
        self.generation_evaluator = generation_evaluator
        self.generation_loader = generation_loader
        self.validation_every_epochs = validation_every_epochs
        self.checkpoint_every_epochs = checkpoint_every_epochs
        self.generation_every_epochs = generation_every_epochs
        self.r_precision_selection = r_precision_selection
        self.render_every_epochs = render_every_epochs
        self.render_samples = render_samples
        self.render_max_frames = render_max_frames
        self.video_renderer = video_renderer
        self.generation_seed = generation_seed
        self.best_validation = float("inf")
        self.best_fid = float("inf")
        self.best_r_precision = float("-inf")
        self.best_contact = float("-inf")
        self.best_joint = float("inf")
        self.joint_metric_reference: dict[str, float] = {}
        self.global_step = 0
        self.start_epoch = 1

    def _trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group["params"]
            if parameter.requires_grad
        ]

    def fit(
        self,
        train_loader: Iterable[Mapping[str, object]],
        validation_loader: Iterable[Mapping[str, object]],
        epochs: int,
    ) -> None:
        try:
            self.total_training_steps = max(epochs * len(train_loader), 1)
        except TypeError:
            self.total_training_steps = 1
        if self.endpoint_geometry is not None:
            self.endpoint_geometry.set_total_steps(self.total_training_steps)
        self._update_parameter_stage()
        history_path = self.output_dir / "history.jsonl"
        pending_history: list[str] = []
        for epoch in range(self.start_epoch, epochs + 1):
            train_metrics = self._run_epoch(
                train_loader, training=True, label=f"coupling {epoch}/{epochs}"
            )
            validation_metrics = (
                self._run_epoch(
                    validation_loader, training=False, label=f"valid {epoch}/{epochs}"
                )
                if self._should_validate(epoch, epochs)
                else None
            )
            generation_metrics = (
                self._evaluate_generation() if self._should_generate(epoch) else None
            )
            if self._should_render(epoch):
                self._render_generation(epoch)
            pending_history.append(
                json.dumps(
                    {
                        "epoch": epoch,
                        "step": self.global_step,
                        "train": train_metrics,
                        "validation": validation_metrics,
                        "generation": generation_metrics,
                    }
                )
                + "\n"
            )
            checkpoint_metrics = dict(validation_metrics or train_metrics)
            if generation_metrics is not None:
                checkpoint_metrics.update(generation_metrics)
            validation_improved = (
                validation_metrics is not None
                and validation_metrics["total"] < self.best_validation
            )
            fid_improved = (
                generation_metrics is not None
                and generation_metrics["light_fid"] < self.best_fid
            )
            r_precision_key = f"light_r_precision_{self.r_precision_selection}"
            r_precision_improved = (
                generation_metrics is not None
                and generation_metrics[r_precision_key] > self.best_r_precision
            )
            contact_improved = (
                generation_metrics is not None
                and "light_contact_f1" in generation_metrics
                and generation_metrics["light_contact_f1"] > self.best_contact
            )
            joint_improved = (
                generation_metrics is not None
                and "joint_selection_score" in generation_metrics
                and generation_metrics["joint_selection_score"] < self.best_joint
            )
            if validation_metrics is not None and validation_improved:
                self.best_validation = validation_metrics["total"]
            if generation_metrics is not None and fid_improved:
                self.best_fid = generation_metrics["light_fid"]
            if generation_metrics is not None and r_precision_improved:
                self.best_r_precision = generation_metrics[r_precision_key]
            if generation_metrics is not None and contact_improved:
                self.best_contact = generation_metrics["light_contact_f1"]
            if generation_metrics is not None and joint_improved:
                self.best_joint = generation_metrics["joint_selection_score"]
            should_checkpoint = self._should_checkpoint(epoch, epochs)
            if should_checkpoint or epoch == epochs:
                with history_path.open("a") as stream:
                    stream.writelines(pending_history)
                pending_history.clear()
            if should_checkpoint:
                self._save_resume_checkpoint("latest.pt", epoch, checkpoint_metrics)
            if validation_improved:
                self._save_inference_checkpoint("best.pt", epoch, checkpoint_metrics)
            if fid_improved:
                self._save_inference_checkpoint(
                    "best_fid.pt", epoch, checkpoint_metrics
                )
            if r_precision_improved:
                self._save_inference_checkpoint(
                    "best_r_precision.pt", epoch, checkpoint_metrics
                )
            if contact_improved:
                self._save_inference_checkpoint(
                    "best_contact.pt", epoch, checkpoint_metrics
                )
            if joint_improved:
                self._save_inference_checkpoint(
                    "best_joint.pt", epoch, checkpoint_metrics
                )
            print(
                self._format_metrics(
                    epoch,
                    epochs,
                    train_metrics,
                    validation_metrics,
                    generation_metrics,
                ),
                flush=True,
            )

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        payload = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        if payload.get("training_mode") != self.training_mode:
            raise ValueError(
                f"Checkpoint mode {payload.get('training_mode')!r} cannot resume "
                f"{self.training_mode!r} training"
            )
        if self.training_mode == "any_stream_joint_flow" and int(
            payload.get("any_stream_schema_version", -1)
        ) != 2:
            raise ValueError(
                "The resume checkpoint uses the retired seven-path Any-Stream "
                "schema; start the mask-routed model from the Text2HOI initializer"
            )
        if payload.get("checkpoint_type") == "inference" or "optimizer" not in payload:
            raise ValueError(
                "Inference-only best checkpoints cannot resume training; use latest.pt instead"
            )
        self.model.load_state_dict(payload["model"])
        self.condition_encoder.load_state_dict(payload["condition_encoder"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        self.best_validation = float(payload.get("best_validation", float("inf")))
        self.best_fid = float(payload.get("best_fid", float("inf")))
        self.best_r_precision = float(payload.get("best_r_precision", float("-inf")))
        self.best_contact = float(payload.get("best_contact", float("-inf")))
        self.best_joint = float(payload.get("best_joint", float("inf")))
        reference = payload.get("joint_metric_reference", {})
        if not isinstance(reference, Mapping):
            raise ValueError("Checkpoint joint_metric_reference must be a mapping")
        self.joint_metric_reference = {
            str(name): float(value) for name, value in reference.items()
        }
        saved_initialization = payload.get("initialization_checkpoint")
        if saved_initialization is not None:
            self.initialization_checkpoint = str(saved_initialization)
        task_sampler_state = payload.get("task_sampler")
        if self.task_sampler is not None and task_sampler_state is not None:
            if not isinstance(task_sampler_state, Mapping):
                raise ValueError("Checkpoint task_sampler state must be a mapping")
            self.task_sampler.load_state_dict(task_sampler_state)
        self.global_step = int(payload.get("global_step", 0))
        self.start_epoch = int(payload["epoch"]) + 1

    def _should_validate(self, epoch: int, epochs: int) -> bool:
        return self.validation_every_epochs > 0 and (
            epoch % self.validation_every_epochs == 0 or epoch == epochs
        )

    def _should_checkpoint(self, epoch: int, epochs: int) -> bool:
        return self.checkpoint_every_epochs > 0 and (
            epoch % self.checkpoint_every_epochs == 0 or epoch == epochs
        )

    def _should_generate(self, epoch: int) -> bool:
        return (
            self.generation_evaluator is not None
            and self.generation_loader is not None
            and self.generation_every_epochs > 0
            and epoch % self.generation_every_epochs == 0
        )

    def _evaluate_generation(self) -> dict[str, float]:
        if self.generation_evaluator is None or self.generation_loader is None:
            raise RuntimeError(
                "Generation evaluation was requested without evaluator and loader"
            )
        self.model.eval()
        self.condition_encoder.eval()
        metrics = self.generation_evaluator.evaluate(
            self.generation_loader, self.generation_seed
        )
        if self.training_mode == "any_stream_joint_flow":
            metrics = dict(metrics)
            metrics["joint_selection_score"] = self._joint_selection_score(metrics)
        return metrics

    def _joint_selection_score(self, metrics: Mapping[str, float]) -> float:
        error_names = (
            "light_fid",
            "any_stream_body_hand_to_object_object_center_error_m",
            "any_stream_body_hand_to_object_object_v2v_error_m",
            "any_stream_body_object_to_hand_hand_jpe_mm",
            "any_stream_hand_object_to_body_body_root_relative_mpjpe_mm",
            "any_stream_hand_object_to_body_root_translation_error_mm",
        )
        contact_names = (
            "any_stream_body_hand_to_object_contact_f1",
            "any_stream_body_object_to_hand_contact_f1",
        )
        missing = [
            name for name in (*error_names, *contact_names) if name not in metrics
        ]
        if missing:
            raise KeyError(
                "Joint Any-Stream checkpoint selection lacks metrics: "
                + ", ".join(missing)
            )
        if not self.joint_metric_reference:
            self.joint_metric_reference = {
                name: max(abs(float(metrics[name])), 1e-8) for name in error_names
            }
        normalized_errors = [
            float(metrics[name]) / self.joint_metric_reference[name]
            for name in error_names
        ]
        contact_deficits = [1.0 - float(metrics[name]) for name in contact_names]
        return sum((*normalized_errors, *contact_deficits)) / (
            len(normalized_errors) + len(contact_deficits)
        )

    def _should_render(self, epoch: int) -> bool:
        return (
            self.generation_evaluator is not None
            and self.generation_loader is not None
            and self.video_renderer is not None
            and self.render_every_epochs > 0
            and epoch % self.render_every_epochs == 0
        )

    def _render_generation(self, epoch: int) -> None:
        if (
            self.generation_evaluator is None
            or self.generation_loader is None
            or self.video_renderer is None
        ):
            raise RuntimeError(
                "Generation rendering was requested without evaluator, loader, and renderer"
            )
        self.model.eval()
        self.condition_encoder.eval()
        self.generation_evaluator.render_samples(
            self.generation_loader,
            self.video_renderer,
            self.output_dir / "visualizations" / f"epoch_{epoch:04d}",
            self.render_samples,
            self.render_max_frames,
            self.generation_seed,
        )

    def _run_epoch(
        self, loader: Iterable[Mapping[str, object]], training: bool, label: str
    ) -> dict[str, float]:
        self.model.train(training)
        self.condition_encoder.train(training)
        self.vae.eval()
        if training and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        totals: dict[str, torch.Tensor] = {}
        batches = 0
        validation_generator = None
        validation_task_state = None
        if not training:
            validation_generator = torch.Generator(device=self.device).manual_seed(
                self.generation_seed + 17
            )
            if self.task_sampler is not None:
                validation_task_state = self.task_sampler.state_dict()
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
            for batch in progress:
                (
                    motion,
                    frame_lengths,
                    captions,
                    obj_bps,
                    object_points,
                    collections,
                    sequence_names,
                ) = self._move_batch(batch)
                latent_target = encode_posterior_means(
                    self.vae, motion, self.amp_dtype if self.amp_enabled else None
                )
                stream_lengths = latent_lengths(
                    frame_lengths, self.vae.downsample_levels
                )
                target = self.normalizer.normalize(latent_target)
                if training:
                    self._update_learning_rate()
                    self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    source = {
                        name: torch.randn(
                            target[name].shape,
                            dtype=target[name].dtype,
                            device=target[name].device,
                            generator=validation_generator,
                        )
                        for name in STREAMS
                    }
                    timestep = torch.rand(
                        frame_lengths.shape[0],
                        device=self.device,
                        generator=validation_generator,
                    )
                    task_metrics: dict[str, torch.Tensor] = {}
                    observation_mask = None
                    if self.task_sampler is None:
                        path = {
                            name: interpolate(source[name], target[name], timestep)
                            for name in STREAMS
                        }
                        velocity_target = {
                            name: target[name] - source[name] for name in STREAMS
                        }
                    else:
                        task_batch = self.task_sampler.sample(
                            frame_lengths.shape[0],
                            self.device,
                            generator=validation_generator,
                        )
                        observation_mask = task_batch.observation_mask
                        path, velocity_target = build_any_stream_path(
                            source,
                            target,
                            timestep,
                            observation_mask,
                        )
                        task_metrics = task_batch.fractions()
                    condition = self.condition_encoder(
                        captions,
                        obj_bps,
                        drop_probability=self.condition_drop_probability
                        if training
                        else 0.0,
                    )
                    prediction = self.model(
                        path,
                        timestep,
                        condition,
                        stream_lengths,
                        observation_mask=observation_mask,
                    )
                    flow_loss, losses = summed_stream_flow_mse(
                        prediction,
                        velocity_target,
                        stream_lengths,
                        observation_mask=observation_mask,
                    )
                    routing_balance = getattr(
                        self.model, "routing_balance_loss", total_zero(losses)
                    )
                    total = flow_loss + self.routing_balance_weight * routing_balance
                geometry_metrics: dict[str, torch.Tensor] = {}
                if training and self.endpoint_geometry is not None:
                    with torch.autocast(device_type=self.device.type, enabled=False):
                        geometry_loss, geometry_metrics = self.endpoint_geometry(
                            prediction=prediction,
                            path=path,
                            timestep=timestep,
                            normalized_motion=motion,
                            frame_lengths=frame_lengths,
                            object_points=object_points,
                            collections=collections,
                            sequence_names=sequence_names,
                            global_step=self.global_step,
                            observation_mask=observation_mask,
                        )
                    total = total + geometry_loss
                if training:
                    self.scaler.scale(total).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self._trainable_parameters(), self.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.global_step += 1
                values = {
                    "total": total,
                    "routing_balance": routing_balance,
                    **losses,
                    **task_metrics,
                    **geometry_metrics,
                }
                for name, value in values.items():
                    if name not in totals:
                        totals[name] = value.detach().clone()
                    else:
                        totals[name].add_(value.detach())
                batches += 1
        if validation_task_state is not None and self.task_sampler is not None:
            self.task_sampler.load_state_dict(validation_task_state)
        if batches == 0:
            raise RuntimeError("The HOI data loader returned no batches")
        metrics = {
            name: float((value / batches).cpu()) for name, value in totals.items()
        }
        if training and self.device.type == "cuda":
            metrics["gpu_peak_gib"] = (
                torch.cuda.max_memory_allocated(self.device) / 1024**3
            )
            metrics["gpu_peak_reserved_gib"] = (
                torch.cuda.max_memory_reserved(self.device) / 1024**3
            )
        if training:
            metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        return metrics

    def _update_learning_rate(self) -> None:
        self._update_parameter_stage()
        step = min(self.global_step + 1, self.total_training_steps)
        warmup_steps = round(self.lr_warmup_fraction * self.total_training_steps)
        if warmup_steps > 0 and step <= warmup_steps:
            scale = step / warmup_steps
        else:
            cosine_steps = max(self.total_training_steps - warmup_steps, 1)
            progress = min(max((step - warmup_steps) / cosine_steps, 0.0), 1.0)
            scale = self.lr_min_ratio + 0.5 * (1.0 - self.lr_min_ratio) * (
                1.0 + math.cos(math.pi * progress)
            )
        for base_learning_rate, group in zip(
            self.base_learning_rates, self.optimizer.param_groups
        ):
            group["lr"] = base_learning_rate * scale

    def _update_parameter_stage(self) -> None:
        freeze_steps = round(
            getattr(self, "warm_start_freeze_fraction", 0.0)
            * self.total_training_steps
        )
        freeze_backbone = freeze_steps > 0 and self.global_step < freeze_steps
        if freeze_backbone == getattr(self, "_backbone_frozen", None):
            return
        for parameter in getattr(self, "_adaptation_parameters", ()):
            parameter.requires_grad_(True)
        for parameter in getattr(self, "_backbone_parameters", ()):
            parameter.requires_grad_(not freeze_backbone)
        for parameter in getattr(self, "_condition_parameters", ()):
            parameter.requires_grad_(not freeze_backbone)
        self._backbone_frozen = freeze_backbone

    def _move_batch(
        self,
        batch: Mapping[str, object],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[str],
        torch.Tensor,
        torch.Tensor | None,
        list[str],
        list[str],
    ]:
        motion = batch.get("motion")
        lengths = batch.get("lengths")
        captions = batch.get("captions")
        obj_bps = batch.get("obj_bps")
        object_points = batch.get("object_points")
        collections = batch.get("collections")
        sequence_names = batch.get("sequence_names")
        if not isinstance(motion, torch.Tensor) or not isinstance(
            lengths, torch.Tensor
        ):
            raise TypeError("Direct coupling batch is missing motion or lengths")
        if not isinstance(captions, list) or not all(
            isinstance(caption, str) and caption for caption in captions
        ):
            raise TypeError("Direct coupling batch is missing captions")
        if not isinstance(obj_bps, torch.Tensor):
            raise TypeError("Direct coupling batch is missing obj_bps")
        if object_points is not None and not isinstance(object_points, torch.Tensor):
            raise TypeError("Batch object_points must be a tensor when present")
        if not isinstance(collections, list) or not all(
            isinstance(value, str) for value in collections
        ):
            if self.endpoint_geometry is not None:
                raise TypeError("Endpoint geometry requires collection metadata")
            collections = [""] * motion.shape[0]
        if not isinstance(sequence_names, list) or not all(
            isinstance(value, str) for value in sequence_names
        ):
            if self.endpoint_geometry is not None:
                raise TypeError("Endpoint geometry requires sequence-name metadata")
            sequence_names = [""] * motion.shape[0]
        if (
            len(collections) != motion.shape[0]
            or len(sequence_names) != motion.shape[0]
        ):
            raise ValueError("Batch metadata and motion batch size do not match")
        return (
            motion.to(self.device, non_blocking=True),
            lengths.to(self.device, non_blocking=True).long(),
            [str(caption) for caption in captions],
            obj_bps.to(self.device, non_blocking=True),
            None
            if object_points is None
            else object_points.to(self.device, non_blocking=True),
            [str(collection) for collection in collections],
            [str(sequence_name) for sequence_name in sequence_names],
        )

    def _checkpoint_metadata(
        self,
        epoch: int,
        metrics: Mapping[str, float],
    ) -> dict[str, object]:
        return {
            "training_mode": self.training_mode,
            "epoch": epoch,
            "global_step": self.global_step,
            "best_validation": self.best_validation,
            "best_fid": self.best_fid,
            "best_r_precision": self.best_r_precision,
            "best_contact": self.best_contact,
            "best_joint": self.best_joint,
            "joint_metric_reference": dict(self.joint_metric_reference),
            "r_precision_selection": self.r_precision_selection,
            "any_stream_conditioning": self.task_sampler is not None,
            "any_stream_schema_version": 2 if self.task_sampler is not None else None,
            "any_stream_tasks": (
                [task.name for task in ANY_STREAM_TASKS]
                if self.task_sampler is not None
                else None
            ),
            "initialization_checkpoint": self.initialization_checkpoint,
            "task_sampler": (
                self.task_sampler.state_dict()
                if self.task_sampler is not None
                else None
            ),
            "metrics": dict(metrics),
            "model": self.model.state_dict(),
            "condition_encoder": self.condition_encoder.state_dict(),
        }

    def _save_resume_checkpoint(
        self, filename: str, epoch: int, metrics: Mapping[str, float]
    ) -> None:
        payload = self._checkpoint_metadata(epoch, metrics)
        payload.update(
            {
                "checkpoint_type": "resume",
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
            }
        )
        torch.save(payload, self.output_dir / filename)

    def _save_inference_checkpoint(
        self, filename: str, epoch: int, metrics: Mapping[str, float]
    ) -> None:
        payload = self._checkpoint_metadata(epoch, metrics)
        payload["checkpoint_type"] = "inference"
        torch.save(payload, self.output_dir / filename)

    @staticmethod
    def _format_metrics(
        epoch: int,
        epochs: int,
        train: Mapping[str, float],
        validation: Mapping[str, float] | None,
        generation: Mapping[str, float] | None,
    ) -> str:
        result = (
            f"epoch={epoch:04d}/{epochs:04d} | "
            f"tr loss={train['total']:.5f} B/H/O={train['body']:.5f}/{train['hand']:.5f}/{train['object']:.5f}"
        )
        result += f" MoCE={train['routing_balance']:.5f}"
        if "task_fraction_text_to_hoi" in train:
            result += (
                f" Mix={train['task_fraction_text_to_hoi']:.2f}/"
                f"{train['task_fraction_body_hand_to_object']:.2f}/"
                f"{train['task_fraction_body_object_to_hand']:.2f}/"
                f"{train['task_fraction_hand_object_to_body']:.2f}"
            )
        if "geometry" in train:
            result += (
                f" Geo={train['geometry']:.5f} BCE/Dice="
                f"{train['geometry_contact_bce']:.3f}/{train['geometry_contact_dice']:.3f}"
                f" cF1/R={train['geometry_contact_f1']:.3f}/{train['geometry_contact_recall']:.3f}"
                f" CP={train['geometry_contact_pred_fraction']:.3f}/{train['geometry_contact_gt_fraction']:.3f}"
                f" A/E={train['geometry_anchor']:.3f}/{train['geometry_episode']:.3f}"
                f" Comp={train['geometry_body_completion']:.3f}/"
                f"{train['geometry_hand_completion']:.3f}/"
                f"{train['geometry_object_completion']:.3f}"
            )
            if (
                train["geometry_body_to_object"] > 0.0
                or train["geometry_object_to_body"] > 0.0
            ):
                result += (
                    f" P={train['geometry_body_to_object']:.5f}/"
                    f"{train['geometry_object_to_body']:.5f}"
                    f" SDF={train['geometry_sdf_valid_fraction']:.2f}"
                )
        if "gpu_peak_gib" in train:
            result += (
                f" VRAM A/R={train['gpu_peak_gib']:.1f}/"
                f"{train['gpu_peak_reserved_gib']:.1f}GiB"
            )
        if "learning_rate" in train:
            result += f" lr={train['learning_rate']:.2e}"
        if validation is not None:
            result += (
                f" | va loss={validation['total']:.5f} B/H/O="
                f"{validation['body']:.5f}/{validation['hand']:.5f}/{validation['object']:.5f}"
            )
        if generation is not None:
            result += (
                f" | FID={generation['light_fid']:.4f}"
                f" R@1/2/3={generation['light_r_precision_top1']:.4f}/"
                f"{generation['light_r_precision_top2']:.4f}/{generation['light_r_precision_top3']:.4f}"
            )
        if generation is not None and "light_contact_f1" in generation:
            result += f" C-F1={generation['light_contact_f1']:.4f}"
        if generation is not None and "joint_selection_score" in generation:
            result += f" Joint={generation['joint_selection_score']:.4f}"
        object_prefix = "any_stream_body_hand_to_object_"
        hand_prefix = "any_stream_body_object_to_hand_"
        body_prefix = "any_stream_hand_object_to_body_"
        conditional_keys = (
            object_prefix + "object_center_error_m",
            object_prefix + "object_v2v_error_m",
            object_prefix + "contact_f1",
            hand_prefix + "hand_jpe_mm",
            hand_prefix + "contact_f1",
            body_prefix + "body_root_relative_mpjpe_mm",
            body_prefix + "root_translation_error_mm",
        )
        if generation is not None and all(
            name in generation for name in conditional_keys
        ):
            result += (
                " | AS O-Ec/Ev/F1="
                f"{generation[conditional_keys[0]]:.4f}/"
                f"{generation[conditional_keys[1]]:.4f}/"
                f"{generation[conditional_keys[2]]:.4f}"
                " H-JPE/F1="
                f"{generation[conditional_keys[3]]:.2f}/"
                f"{generation[conditional_keys[4]]:.4f}"
                " B-MPJPE/Root="
                f"{generation[conditional_keys[5]]:.2f}/"
                f"{generation[conditional_keys[6]]:.2f}"
            )
        return result


def total_zero(losses: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return next(iter(losses.values())).new_zeros(())


def _resolve_amp_dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError("amp_dtype must be fp16 or bf16")


def compact_best_checkpoints(output_dir: str | Path) -> tuple[list[Path], list[Path]]:
    output_path = Path(output_dir)
    compacted: list[Path] = []
    removed_invalid: list[Path] = []
    for filename in BEST_CHECKPOINT_FILENAMES:
        checkpoint_path = output_path / filename
        if not checkpoint_path.exists():
            continue
        try:
            payload = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
        except (OSError, RuntimeError, ValueError):
            checkpoint_path.unlink()
            removed_invalid.append(checkpoint_path)
            continue
        if payload.get("training_mode") not in {
            "direct_joint_flow",
            "any_stream_joint_flow",
        }:
            raise ValueError(
                f"{checkpoint_path} is not a supported coupling-flow checkpoint"
            )
        if payload.get("checkpoint_type") == "inference" or "optimizer" not in payload:
            continue
        compact_payload = {
            key: payload[key]
            for key in (
                "training_mode",
                "epoch",
                "global_step",
                "best_validation",
                "best_fid",
                "best_r_precision",
                "best_contact",
                "best_joint",
                "joint_metric_reference",
                "r_precision_selection",
                "any_stream_conditioning",
                "any_stream_schema_version",
                "any_stream_tasks",
                "initialization_checkpoint",
                "task_sampler",
                "metrics",
                "model",
                "condition_encoder",
            )
            if key in payload
        }
        compact_payload["checkpoint_type"] = "inference"
        torch.save(compact_payload, checkpoint_path)
        compacted.append(checkpoint_path)
    return compacted, removed_invalid
