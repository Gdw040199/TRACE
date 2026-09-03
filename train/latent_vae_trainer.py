# Adapted from https://github.com/ai-lh/MotionHiFlow/blob/e0a1605/src/pipelines/vae_trainer.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Protocol

import torch
from torch import nn
from tqdm.auto import tqdm

from metrics import reconstruction_metrics
from model.latent_hoi import SplitTemporalVAE


class ReconstructionFIDEvaluator(Protocol):
    def evaluate(
        self,
        model: torch.nn.Module,
        loader: Iterable[dict[str, object]],
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> float: ...


class ReconstructionVideoRenderer(Protocol):
    def render(
        self,
        target: object,
        reconstruction: object,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
    ) -> Path: ...


class LatentVAETrainer:
    def __init__(
        self,
        model: SplitTemporalVAE,
        output_dir: str | Path,
        learning_rate: float,
        weight_decay: float,
        beta: float,
        grad_clip: float,
        device: str,
        amp: bool,
        amp_dtype: str = "bf16",
        motion_mean: torch.Tensor | None = None,
        motion_std: torch.Tensor | None = None,
        fid_evaluator: ReconstructionFIDEvaluator | None = None,
        fid_every_epochs: int = 0,
        render_every_epochs: int = 0,
        render_samples: int = 1,
        render_max_frames: int = 120,
        video_renderer: ReconstructionVideoRenderer | None = None,
    ) -> None:
        self.device = self._resolve_device(device)
        self.model = model.to(self.device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.beta = beta
        self.grad_clip = grad_clip
        self.amp_enabled = amp and self.device.type == "cuda"
        self.amp_dtype = self._resolve_amp_dtype(amp_dtype)
        if self.amp_enabled and self.amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print("amp_dtype=bf16 unavailable; falling back to fp16", flush=True)
            self.amp_dtype = torch.float16
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled and self.amp_dtype == torch.float16
        )
        self.motion_mean = None if motion_mean is None else motion_mean.to(self.device).reshape(-1)
        self.motion_std = None if motion_std is None else motion_std.to(self.device).reshape(-1)
        if self.motion_mean is not None and self.motion_std is not None:
            self.model.set_normalization(self.motion_mean, self.motion_std)
        self.fid_evaluator = fid_evaluator
        self.fid_every_epochs = fid_every_epochs
        self.render_every_epochs = render_every_epochs
        self.render_samples = render_samples
        self.render_max_frames = render_max_frames
        self.video_renderer = video_renderer
        self.best_reconstruction = float("inf")
        self.best_fid = float("inf")
        self.global_step = 0
        self.start_epoch = 1

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @staticmethod
    def _resolve_amp_dtype(name: str) -> torch.dtype:
        if name == "fp16":
            return torch.float16
        if name == "bf16":
            return torch.bfloat16
        raise ValueError("VAE amp_dtype must be fp16 or bf16")

    def fit(
        self,
        train_loader: Iterable[dict[str, object]],
        epochs: int,
        validation_loader: Iterable[dict[str, object]] | None = None,
    ) -> None:
        history_path = self.output_dir / "history.jsonl"
        for epoch in range(self.start_epoch, epochs + 1):
            train_metrics = self._run_epoch(train_loader, training=True, label=f"train {epoch}/{epochs}")
            validation_metrics = (
                self._run_epoch(validation_loader, training=False, label=f"valid {epoch}/{epochs}")
                if validation_loader
                else None
            )
            if validation_metrics is not None and self._should_evaluate_fid(epoch):
                validation_metrics["light_fid"] = self._evaluate_fid(validation_loader)
            monitored = validation_metrics or train_metrics
            record = {"epoch": epoch, "step": self.global_step, "train": train_metrics, "validation": validation_metrics}
            with history_path.open("a") as history_file:
                history_file.write(json.dumps(record) + "\n")
            reconstruction_improved = monitored["reconstruction"] < self.best_reconstruction
            fid_improved = "light_fid" in monitored and monitored["light_fid"] < self.best_fid
            if reconstruction_improved:
                self.best_reconstruction = monitored["reconstruction"]
            if fid_improved:
                self.best_fid = monitored["light_fid"]
            self._save_checkpoint("latest.pt", epoch, monitored)
            self._save_checkpoint("last.pt", epoch, monitored)
            self._save_checkpoint("last_finite.pt", epoch, monitored)
            if reconstruction_improved:
                self._save_checkpoint("best.pt", epoch, monitored)
            if fid_improved:
                self._save_checkpoint("best_fid.pt", epoch, monitored)
            if validation_loader is not None and self._should_render(epoch):
                self._render_validation_samples(validation_loader, epoch)
            print(self._format_metrics(epoch, epochs, train_metrics, validation_metrics), flush=True)

    def load_checkpoint(self, checkpoint_path: str | Path, learning_rate: float | None = None) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location=self.device)
        if payload.get("layout_version") != self.model.layout.checkpoint_version:
            raise ValueError(
                "This checkpoint predates the corrected LIGHT layout "
                "body[0:66] + hand[66:186] + object[186:195] and cannot be resumed."
            )
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if learning_rate is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
        if "scaler" in payload:
            self.scaler.load_state_dict(payload["scaler"])
        self.global_step = int(payload.get("global_step", 0))
        self.best_reconstruction = float(payload.get("best_reconstruction", float("inf")))
        self.best_fid = float(payload.get("best_fid", float("inf")))
        self.start_epoch = int(payload["epoch"]) + 1
        print(
            f"resumed_checkpoint={checkpoint_path} start_epoch={self.start_epoch} "
            f"learning_rate={self.optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )

    def _should_evaluate_fid(self, epoch: int) -> bool:
        return self.fid_evaluator is not None and self.fid_every_epochs > 0 and epoch % self.fid_every_epochs == 0

    def _evaluate_fid(self, validation_loader: Iterable[dict[str, object]]) -> float:
        if self.fid_evaluator is None or self.motion_mean is None or self.motion_std is None:
            raise RuntimeError("LIGHT FID requires an evaluator and normalization statistics")
        return self.fid_evaluator.evaluate(self.model, validation_loader, self.motion_mean, self.motion_std)

    def _should_render(self, epoch: int) -> bool:
        return self.render_every_epochs > 0 and epoch % self.render_every_epochs == 0

    def _render_validation_samples(self, validation_loader: Iterable[dict[str, object]], epoch: int) -> None:
        if self.motion_mean is None or self.motion_std is None:
            raise RuntimeError("Periodic reconstruction videos require normalization statistics")
        if self.video_renderer is None:
            raise RuntimeError("Periodic rendering is enabled but no mesh renderer was configured")

        batch = next(iter(validation_loader))
        motion, lengths = self._move_batch(batch)
        self.model.eval()
        with torch.no_grad():
            output = self.model(motion, lengths, sample_posterior=False)
        target = output["target"].float() * self.motion_std.view(1, 1, -1) + self.motion_mean.view(1, 1, -1)
        reconstruction = output["reconstruction"].float() * self.motion_std.view(1, 1, -1) + self.motion_mean.view(1, 1, -1)
        sequence_names = batch["sequence_names"]
        collections = batch["collections"]
        if not isinstance(sequence_names, list) or not isinstance(collections, list):
            raise TypeError("Batch must contain sequence names and collections for periodic visualization")
        output_dir = self.output_dir / "visualizations" / f"epoch_{epoch:04d}"
        for index in range(min(self.render_samples, target.shape[0])):
            length = min(int(lengths[index].item()), self.render_max_frames)
            safe_name = "".join(character if character.isalnum() or character in "-_" else "_" for character in sequence_names[index])
            self.video_renderer.render(
                target[index, :length].detach().cpu().numpy(),
                reconstruction[index, :length].detach().cpu().numpy(),
                collections[index],
                sequence_names[index],
                output_dir / f"{index:02d}_{safe_name}.mp4",
            )

    def _run_epoch(self, loader: Iterable[dict[str, object]], training: bool, label: str) -> dict[str, float]:
        self.model.train(training)
        sums: dict[str, float] = {}
        count = 0
        overflow_skips = 0
        consecutive_overflow_skips = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            progress = tqdm(loader, desc=label, unit="batch", dynamic_ncols=True, leave=False, mininterval=1.0)
            for batch in progress:
                motion, lengths = self._move_batch(batch)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    output = self.model(motion, lengths)
                    losses = self.model.loss(output, beta=self.beta)
                if not all(bool(torch.isfinite(value).all()) for value in losses.values()):
                    raise FloatingPointError(
                        f"Non-finite VAE loss during {label}; training stopped before checkpoint overwrite"
                    )
                with torch.no_grad():
                    metric_values = dict(losses)
                    metric_values.update(
                        reconstruction_metrics(
                            output["reconstruction"].float(),
                            output["target"].float(),
                            lengths,
                            self.model.layout,
                            mean=self.motion_mean,
                            std=self.motion_std,
                        )
                    )
                if training:
                    self.scaler.scale(losses["total"]).backward()
                    self.scaler.unscale_(self.optimizer)
                    gradient_norm = nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip, error_if_nonfinite=False
                    )
                    if not torch.isfinite(gradient_norm):
                        if self.amp_enabled and self.amp_dtype == torch.float16:
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            overflow_skips += 1
                            consecutive_overflow_skips += 1
                            if consecutive_overflow_skips > 8:
                                raise FloatingPointError(
                                    f"AMP overflow persisted for {consecutive_overflow_skips} steps during {label}"
                                )
                            progress.set_postfix(loss=f"{sums.get('total', 0.0) / max(count, 1):.4f}", skip="amp")
                            continue
                        if not self._parameters_are_finite():
                            raise FloatingPointError(
                                f"Non-finite VAE parameters during {label}; training stopped before checkpoint overwrite"
                            )
                        raise FloatingPointError(
                            f"Non-finite VAE gradients during {label}; training stopped before optimizer update"
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.global_step += 1
                    consecutive_overflow_skips = 0
                for key, value in metric_values.items():
                    sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
                count += 1
                progress.set_postfix(loss=f"{sums['total'] / count:.4f}")
        if count == 0:
            raise RuntimeError("The data loader produced no batches; check batch size and split files")
        metrics = {key: value / count for key, value in sums.items()}
        metrics["amp_overflow_skips"] = float(overflow_skips)
        return metrics

    def _parameters_are_finite(self) -> bool:
        return all(torch.isfinite(parameter).all() for parameter in self.model.parameters())

    def _move_batch(self, batch: dict[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
        motion, lengths = batch["motion"], batch["lengths"]
        if not isinstance(motion, torch.Tensor) or not isinstance(lengths, torch.Tensor):
            raise TypeError("Batch must contain tensor motion and lengths")
        return motion.to(self.device, non_blocking=True), lengths.to(self.device, non_blocking=True)

    def _save_checkpoint(self, filename: str, epoch: int, metrics: dict[str, float]) -> None:
        payload = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_reconstruction": self.best_reconstruction,
            "best_fid": self.best_fid,
            "layout_version": self.model.layout.checkpoint_version,
            "metrics": metrics,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        torch.save(payload, self.output_dir / filename)

    @staticmethod
    def _format_metrics(
        epoch: int,
        epochs: int,
        train_metrics: dict[str, float],
        validation_metrics: dict[str, float] | None,
    ) -> str:
        train_text = (
            f"tr loss={train_metrics['total']:.5f} rec={train_metrics['reconstruction']:.5f} "
            f"B/H/O={train_metrics['body_reconstruction']:.5f}/"
            f"{train_metrics['hand_reconstruction']:.5f}/{train_metrics['object_reconstruction']:.5f}"
        )
        if validation_metrics is None:
            return f"epoch={epoch:04d}/{epochs:04d} | {train_text}"
        validation_text = (
            f"va loss={validation_metrics['total']:.5f} rec={validation_metrics['reconstruction']:.5f} "
            f"B/H/O={validation_metrics['body_reconstruction']:.5f}/"
            f"{validation_metrics['hand_reconstruction']:.5f}/{validation_metrics['object_reconstruction']:.5f} "
            f"obj={validation_metrics['object_translation_l1_m'] * 100:.2f}cm/"
            f"{validation_metrics['object_rotation_geodesic_deg']:.2f}deg"
        )
        fid_text = ""
        if "light_fid" in validation_metrics:
            fid_text = f" fid={validation_metrics['light_fid']:.4f}"
        overflow_text = ""
        if train_metrics.get("amp_overflow_skips", 0.0) > 0.0:
            overflow_text = f" amp-skip={int(train_metrics['amp_overflow_skips'])}"
        return f"epoch={epoch:04d}/{epochs:04d} | {train_text} | {validation_text}{fid_text}{overflow_text}"
