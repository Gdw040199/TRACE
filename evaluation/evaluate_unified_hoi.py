# Adapted from evaluation/evaluate_coupling_flow.py and MotionGPT3's motion-to-text evaluation entry point.
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

import torch

from data import build_hoi_loader
from evaluation.checkpoint import resolve_device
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
    parser.add_argument("--checkpoint")
    parser.add_argument("--mode", choices=("caption", "qa", "text"), default="caption")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--output-json")
    parser.add_argument("--text-prompt")
    parser.add_argument(
        "--qa-tasks",
        nargs="+",
        choices=(
            "duration",
            "object_motion",
            "contact",
            "contact_phase",
            "active_hand",
            "event_order",
        ),
    )
    parser.add_argument("--streams", nargs="+", choices=("body", "hand", "object"))
    parser.add_argument(
        "--use-hoi-prefix", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dataset", choices=("omomo", "behave", "interact"))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--vae-checkpoint")
    parser.add_argument("--flow-checkpoint")
    parser.add_argument("--flow-config")
    parser.add_argument("--latent-statistics")
    parser.add_argument("--llada-model-path")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--resampler-heads", type=int)
    parser.add_argument("--resampler-depth", type=int)
    parser.add_argument("--resampler-mlp-ratio", type=float)
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--use-lora", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction)
    parser.add_argument("--model-dtype", choices=("bf16", "fp16"))
    parser.add_argument("--contact-threshold-m", type=float)
    parser.add_argument("--translation-threshold-m", type=float)
    parser.add_argument("--rotation-threshold-deg", type=float)
    parser.add_argument("--hand-margin-m", type=float)
    parser.add_argument("--caption-task-weight", type=int)
    parser.add_argument("--light-fid-checkpoint")
    parser.add_argument("--light-text-model-path")
    parser.add_argument("--light-r-precision-batch-size", type=int)
    parser.add_argument("--generation-tokens", type=int)
    parser.add_argument("--generation-steps", type=int)
    parser.add_argument("--generation-temperature", type=float)
    parser.add_argument("--generation-cfg-scale", type=float)
    parser.add_argument("--trailing-eos-loss-weight", type=float)
    parser.add_argument("--bertscore-model-path")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    _configure_cuda(device)
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else _default_checkpoint(Path(args.output_dir))
    )
    if args.mode == "text":
        if not args.text_prompt:
            raise ValueError("--text-prompt is required for --mode text")
        language = _load_text_language(args, checkpoint_path, device)
        answer = language.generate_answers(
            [args.text_prompt],
            prefix=None,
            generation_tokens=args.generation_tokens,
            generation_steps=args.generation_steps,
            temperature=args.generation_temperature,
            cfg_scale=args.generation_cfg_scale,
        )[0]
        result: dict[str, object] = {
            "checkpoint": str(checkpoint_path),
            "mode": "text",
            "prompt": args.text_prompt,
            "answer": answer,
        }
    else:
        model, vae, normalizer, task_factory = _load_unified_model(args, device)
        _load_inference_checkpoint(model, checkpoint_path, device)
        loader = build_hoi_loader(
            data_root=args.data_root,
            dataset=args.dataset,
            split=args.split,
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
        light_evaluator = None
        if args.mode == "caption":
            light_evaluator = LIGHTReconstructionFID(
                args.light_fid_checkpoint,
                args.data_root,
                device,
                args.light_text_model_path,
            )
        evaluator = UnifiedHOITextEvaluator(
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
            enabled_streams=args.streams,
            use_hoi_prefix=args.use_hoi_prefix,
        )
        if args.mode == "caption":
            metrics, records = evaluator.evaluate_captions(loader)
        else:
            metrics, records = evaluator.evaluate_qa(
                loader,
                args.qa_tasks
                or (
                    "duration",
                    "object_motion",
                    "contact",
                    "contact_phase",
                    "active_hand",
                    "event_order",
                ),
            )
        result = {
            "checkpoint": str(checkpoint_path),
            "dataset": args.dataset,
            "split": args.split,
            "mode": args.mode,
            "metrics": metrics,
            "records": records,
        }
    output_path = (
        Path(args.output_json)
        if args.output_json
        else checkpoint_path.with_name(
            f"{checkpoint_path.stem}_{args.mode}_{args.split}.json"
        )
    )
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"unified_hoi_evaluation={output_path}", flush=True)
    if args.mode == "text":
        print(f"answer={result['answer']}", flush=True)
    else:
        print(
            " ".join(
                f"{name}={value:.4f}" for name, value in result["metrics"].items()
            ),
            flush=True,
        )


def _load_unified_model(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[UnifiedHOILanguageModel, object, object, HOILanguageTaskFactory]:
    from model.hoi_language.language_model import LLaDAContinuousPrefixModel

    flow_config = _load_json(args.flow_config)
    statistics, _ = load_flow_statistics(args.flow_checkpoint, args.latent_statistics)
    vae = load_frozen_vae(args.vae_checkpoint, device)
    flow = load_frozen_direct_flow(
        args.flow_checkpoint, flow_config, statistics, device
    )
    language = LLaDAContinuousPrefixModel(
        model_path=args.llada_model_path,
        max_prompt_tokens=args.max_prompt_tokens,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=False,
        use_chat_template=args.use_chat_template,
        answer_tokens=args.generation_tokens,
        torch_dtype=torch.bfloat16 if args.model_dtype == "bf16" else torch.float16,
        trailing_eos_loss_weight=_optional_float(
            getattr(args, "trailing_eos_loss_weight", None), default=1.0
        ),
    )
    model = UnifiedHOILanguageModel(
        flow=flow,
        language=language,
        slots=args.slots,
        resampler_heads=args.resampler_heads,
        resampler_depth=args.resampler_depth,
        resampler_mlp_ratio=args.resampler_mlp_ratio,
    ).to(device)
    normalizer = build_normalizer(statistics, device)
    task_factory = HOILanguageTaskFactory(
        contact_threshold_m=args.contact_threshold_m,
        translation_threshold_m=args.translation_threshold_m,
        rotation_threshold_deg=args.rotation_threshold_deg,
        hand_margin_m=args.hand_margin_m,
        caption_weight=args.caption_task_weight,
        seed=args.seed,
    )
    return model, vae, normalizer, task_factory


def _load_text_language(
    args: argparse.Namespace, checkpoint_path: Path, device: torch.device
) -> object:
    from model.hoi_language.language_model import LLaDAContinuousPrefixModel

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Unified HOI-language checkpoint not found: {checkpoint_path}"
        )
    language = LLaDAContinuousPrefixModel(
        model_path=args.llada_model_path,
        max_prompt_tokens=args.max_prompt_tokens,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=False,
        use_chat_template=args.use_chat_template,
        answer_tokens=args.generation_tokens,
        torch_dtype=torch.bfloat16 if args.model_dtype == "bf16" else torch.float16,
    ).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if payload.get("training_mode") not in {
        "unified_hoi_language_v1",
        "unified_hoi_language_v2",
        "unified_hoi_language_v3",
    }:
        raise ValueError(f"Not a unified HOI-language checkpoint: {checkpoint_path}")
    _validate_answer_canvas(language, payload, checkpoint_path)
    adapters = payload.get("language_adapter")
    if not isinstance(adapters, dict):
        raise ValueError(
            f"Unified HOI-language checkpoint lacks language adapter state: {checkpoint_path}"
        )
    language.load_adapter_state_dict(adapters)
    return language.eval()


def _load_inference_checkpoint(
    model: UnifiedHOILanguageModel, path: Path, device: torch.device
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Unified HOI-language checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("training_mode") not in {
        "unified_hoi_language_v1",
        "unified_hoi_language_v2",
        "unified_hoi_language_v3",
    }:
        raise ValueError(f"Not a unified HOI-language checkpoint: {path}")
    _validate_answer_canvas(model.language, payload, path)
    bridge = payload.get("bridge")
    adapters = payload.get("language_adapter")
    if not isinstance(bridge, Mapping) or not isinstance(adapters, dict):
        raise ValueError(
            f"Unified HOI-language checkpoint lacks bridge or adapter state: {path}"
        )
    model.load_bridge_state_dict(bridge)
    model.language.load_adapter_state_dict(adapters)
    model.eval()


def _load_json(path: str | Path) -> dict[str, object]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing direct-flow configuration: {source}")
    payload = json.loads(source.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Direct-flow configuration must be a JSON object: {source}")
    return payload


def _optional_float(value: object, default: float) -> float:
    return float(default) if value is None else float(value)


def _default_checkpoint(output_dir: Path) -> Path:
    grounded = output_dir / "best_grounded_m2t.pt"
    return grounded if grounded.is_file() else output_dir / "best_m2t.pt"


def _validate_answer_canvas(
    language: object, payload: Mapping[str, object], path: Path
) -> None:
    saved = payload.get("answer_tokens")
    configured = getattr(language, "answer_tokens", None)
    if saved is not None and configured != int(saved):
        raise ValueError(
            f"Checkpoint {path} uses {saved} answer tokens, configured evaluation uses {configured}"
        )


def _configure_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


if __name__ == "__main__":
    main()
