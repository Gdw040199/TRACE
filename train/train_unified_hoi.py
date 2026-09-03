# Adapted from train/train_coupling_flow.py and MotionGPT3's frozen-motion language fine-tuning entry point.
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from data import build_hoi_loader
from evaluation.hoi_text_metrics import UnifiedHOITextEvaluator
from evaluation.light_fid import LIGHTReconstructionFID
from model.hoi_language.tasks import HOILanguageTaskFactory
from model.hoi_language.unified import UnifiedHOILanguageModel
from train.unified_hoi_setup import (
    build_normalizer,
    load_flow_statistics,
    load_frozen_direct_flow,
    load_frozen_vae,
)
from train.unified_hoi_trainer import UnifiedHOILanguageTrainer


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="configs/unified_hoi.json")
    config_args, _ = config_parser.parse_known_args()
    config_path = Path(config_args.config)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing unified HOI-language configuration: {config_path}"
        )
    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.set_defaults(**json.loads(config_path.read_text()))
    parser.add_argument("--dataset", choices=("omomo", "behave", "interact"))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--vae-checkpoint")
    parser.add_argument("--flow-checkpoint")
    parser.add_argument("--flow-config")
    parser.add_argument("--latent-statistics")
    parser.add_argument("--llada-model-path")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--bridge-learning-rate", type=float)
    parser.add_argument("--language-learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--gradient-accumulation", type=int)
    parser.add_argument("--progress-every-batches", type=int)
    parser.add_argument("--lr-warmup-fraction", type=float)
    parser.add_argument("--lr-min-ratio", type=float)
    parser.add_argument("--alignment-epochs", type=int)
    parser.add_argument("--caption-task-weight", type=int)
    parser.add_argument("--caption-full-mask-probability", type=float)
    parser.add_argument(
        "--caption-only-training", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--pair-object-categories", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--grounding-weight", type=float)
    parser.add_argument("--grounding-margin", type=float)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--resampler-heads", type=int)
    parser.add_argument("--resampler-depth", type=int)
    parser.add_argument("--resampler-mlp-ratio", type=float)
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--use-lora", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction)
    parser.add_argument("--model-dtype", choices=("bf16", "fp16"))
    parser.add_argument("--contact-threshold-m", type=float)
    parser.add_argument("--translation-threshold-m", type=float)
    parser.add_argument("--rotation-threshold-deg", type=float)
    parser.add_argument("--hand-margin-m", type=float)
    parser.add_argument("--validation-every-epochs", type=int)
    parser.add_argument("--evaluation-every-epochs", type=int)
    parser.add_argument("--checkpoint-every-epochs", type=int)
    parser.add_argument("--light-fid-checkpoint")
    parser.add_argument("--light-text-model-path")
    parser.add_argument("--light-r-precision-batch-size", type=int)
    parser.add_argument("--generation-tokens", type=int)
    parser.add_argument("--generation-steps", type=int)
    parser.add_argument("--generation-temperature", type=float)
    parser.add_argument("--generation-cfg-scale", type=float)
    parser.add_argument("--trailing-eos-loss-weight", type=float)
    parser.add_argument("--bertscore-model-path")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction)
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"))
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from model.hoi_language.language_model import LLaDAContinuousPrefixModel

    _seed_everything(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    _configure_cuda(device)
    started = time.perf_counter()
    _setup_log("reading direct-flow configuration", started, device)
    flow_config = _load_json(args.flow_config, "direct flow")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True) + "\n"
    )

    _setup_log("loading latent statistics", started, device)
    statistics, statistics_path = load_flow_statistics(
        args.flow_checkpoint, args.latent_statistics
    )
    _setup_log("loading frozen VAE", started, device)
    vae = load_frozen_vae(args.vae_checkpoint, device)
    _setup_log("loading frozen TSC-DiT+MoCE flow", started, device)
    flow = load_frozen_direct_flow(
        args.flow_checkpoint, flow_config, statistics, device
    )
    normalizer = build_normalizer(statistics, device)
    _setup_log("loading local LLaDA-8B weights", started, device)
    language = LLaDAContinuousPrefixModel(
        model_path=args.llada_model_path,
        max_prompt_tokens=args.max_prompt_tokens,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=args.gradient_checkpointing,
        use_chat_template=args.use_chat_template,
        answer_tokens=args.generation_tokens,
        torch_dtype=_model_dtype(args.model_dtype),
        trailing_eos_loss_weight=args.trailing_eos_loss_weight,
    )
    print(
        f"llada_checkpoint=exact class={language.model.__class__.__name__} "
        f"hidden={language.hidden_size} mask_id={language.mask_token_id} "
        f"activation_checkpointing={language.activation_checkpointing_enabled}",
        flush=True,
    )
    model = UnifiedHOILanguageModel(
        flow=flow,
        language=language,
        slots=args.slots,
        resampler_heads=args.resampler_heads,
        resampler_depth=args.resampler_depth,
        resampler_mlp_ratio=args.resampler_mlp_ratio,
    )
    _setup_log(
        f"discovering {args.dataset.upper()} training and validation samples",
        started,
        device,
    )
    task_factory = HOILanguageTaskFactory(
        contact_threshold_m=args.contact_threshold_m,
        translation_threshold_m=args.translation_threshold_m,
        rotation_threshold_deg=args.rotation_threshold_deg,
        hand_margin_m=args.hand_margin_m,
        caption_weight=args.caption_task_weight,
        seed=args.seed,
    )
    train_loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split="train",
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        normalize=True,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=False,
        seed=args.seed,
        random_crop=True,
        random_caption=True,
        continuous=True,
        pair_object_categories=args.pair_object_categories,
    )
    validation_loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split="test",
        batch_size=args.eval_batch_size,
        max_frames=args.max_frames,
        normalize=True,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        random_crop=False,
        random_caption=False,
    )
    caption_evaluator = None
    caption_loader = None
    if args.evaluation_every_epochs > 0:
        _setup_log("loading LIGHT M2T evaluator", started, device)
        light_evaluator = LIGHTReconstructionFID(
            args.light_fid_checkpoint,
            args.data_root,
            device,
            args.light_text_model_path,
        )
        caption_evaluator = UnifiedHOITextEvaluator(
            model=model,
            vae=vae,
            normalizer=normalizer,
            light_evaluator=light_evaluator,
            task_factory=task_factory,
            device=device,
            r_precision_batch_size=args.light_r_precision_batch_size,
            generation_tokens=args.generation_tokens,
            generation_steps=args.generation_steps,
            temperature=args.generation_temperature,
            cfg_scale=args.generation_cfg_scale,
            bertscore_model_path=args.bertscore_model_path,
        )
        caption_loader = validation_loader
    _setup_log(
        "creating optimizer and moving trainable modules to GPU", started, device
    )
    trainer = UnifiedHOILanguageTrainer(
        model=model,
        vae=vae,
        normalizer=normalizer,
        task_factory=task_factory,
        output_dir=output_dir,
        bridge_learning_rate=args.bridge_learning_rate,
        language_learning_rate=args.language_learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        gradient_accumulation=args.gradient_accumulation,
        progress_every_batches=args.progress_every_batches,
        device=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        lr_warmup_fraction=args.lr_warmup_fraction,
        lr_min_ratio=args.lr_min_ratio,
        caption_evaluator=caption_evaluator,
        caption_loader=caption_loader,
        validation_every_epochs=args.validation_every_epochs,
        evaluation_every_epochs=args.evaluation_every_epochs,
        checkpoint_every_epochs=args.checkpoint_every_epochs,
        alignment_epochs=args.alignment_epochs,
        caption_full_mask_probability=args.caption_full_mask_probability,
        grounding_weight=args.grounding_weight,
        grounding_margin=args.grounding_margin,
        caption_only_training=args.caption_only_training,
    )
    if args.resume_checkpoint:
        _setup_log("restoring unified training checkpoint", started, device)
        trainer.load_checkpoint(args.resume_checkpoint)
    groups = model.trainable_groups()
    print(
        f"unified_hoi=flow:frozen llada:{'lora' if args.use_lora else 'frozen'} "
        f"bridge={sum(parameter.numel() for parameter in groups['bridge']) / 1_000_000:.2f}M "
        f"language={sum(parameter.numel() for parameter in groups['language']) / 1_000_000:.2f}M "
        f"slots={args.slots} protocol=v3 caption_only={args.caption_only_training} "
        f"paired={args.pair_object_categories} align={args.alignment_epochs} "
        f"full_mask={args.caption_full_mask_probability:.2f} "
        f"tail_eos={args.trailing_eos_loss_weight:.2f} stats={statistics_path}",
        flush=True,
    )
    trainer.fit(train_loader, validation_loader, epochs=args.epochs)


def _load_json(path: str | Path, name: str) -> dict[str, object]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing {name} configuration: {source}")
    payload = json.loads(source.read_text())
    if not isinstance(payload, dict):
        raise ValueError(
            f"{name.capitalize()} configuration must be a JSON object: {source}"
        )
    return payload


def _model_dtype(name: str) -> torch.dtype:
    return torch.bfloat16 if name == "bf16" else torch.float16


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _configure_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _setup_log(stage: str, started: float, device: torch.device) -> None:
    memory = ""
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        memory = f" VRAM={allocated:.1f}/{reserved:.1f}GiB"
    print(f"[setup +{time.perf_counter() - started:.1f}s] {stage}{memory}", flush=True)


if __name__ == "__main__":
    main()
