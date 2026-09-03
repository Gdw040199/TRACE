# Adapted from LIGHT's two-repeat eval/eval_t2hoi.py final evaluation protocol.
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import build_hoi_loader
from evaluation.checkpoint import (
    load_checkpoint_config,
    load_vae_checkpoint,
    resolve_device,
)
from evaluation.flow_generation import (
    DirectCouplingGenerationSampler,
    FlowGenerationEvaluator,
)
from evaluation.light_fid import LIGHTReconstructionFID
from evaluation.light_protocol_metrics import LIGHT_CONTACT_REGIONS
from model.hoi_flow import (
    HOIConditionEncoder,
    STREAMS,
    TriStreamCouplingDiT,
    load_text_to_hoi_state_dict,
)
from train.online_latents import StreamLatentNormalizer


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="configs/coupling_flow.json")
    config_args, _ = config_parser.parse_known_args()
    config = json.loads(Path(config_args.config).read_text())
    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.set_defaults(**config)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-json")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--generation-batch-size", type=int)
    parser.add_argument("--light-r-precision-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--contact-regions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("Official LIGHT evaluation requires at least one repeat")
    device = resolve_device(args.device)
    _configure_cuda(device)
    checkpoint_path = Path(args.checkpoint or Path(args.output_dir) / "best_contact.pt")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Flow checkpoint not found: {checkpoint_path}")

    vae_config = load_checkpoint_config(args.vae_checkpoint)
    vae = load_vae_checkpoint(args.vae_checkpoint, vae_config, device)
    statistics_path = (
        Path(args.latent_statistics)
        if args.latent_statistics
        else Path(args.output_dir) / "latent_statistics.pt"
    )
    statistics_payload = torch.load(
        statistics_path, map_location="cpu", weights_only=False
    )
    statistics = (
        statistics_payload.get("statistics")
        if isinstance(statistics_payload, dict)
        else None
    )
    if not isinstance(statistics, dict) or set(statistics) != set(STREAMS):
        raise ValueError(f"Invalid direct-flow latent statistics: {statistics_path}")
    latent_dims = {
        name: int(torch.as_tensor(statistics[name]["mean"]).numel()) for name in STREAMS
    }
    normalizer = StreamLatentNormalizer(statistics, device)

    condition_encoder = HOIConditionEncoder(
        args.text_model_path,
        hidden_size=args.hidden_size,
        bps_dim=args.bps_dim,
        max_text_tokens=args.max_text_tokens,
        freeze_text=args.freeze_text,
    ).to(device)
    model = TriStreamCouplingDiT(
        latent_dims,
        hidden_size=args.hidden_size,
        heads=args.heads,
        layers=args.layers,
        num_experts=args.num_experts,
        top_experts=args.top_experts,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("training_mode") != "direct_joint_flow":
        raise ValueError(f"Expected direct_joint_flow checkpoint: {checkpoint_path}")
    load_text_to_hoi_state_dict(model, checkpoint["model"])
    condition_encoder.load_state_dict(checkpoint["condition_encoder"], strict=True)
    del checkpoint
    model.eval()
    condition_encoder.eval()

    loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split="test",
        batch_size=args.generation_batch_size,
        max_frames=args.generation_max_frames,
        normalize=False,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        random_crop=False,
        random_caption=False,
        load_obj_bps=True,
    )
    light_evaluator = LIGHTReconstructionFID(
        args.light_fid_checkpoint,
        args.data_root,
        device,
        args.light_text_model_path,
    )
    sampler = DirectCouplingGenerationSampler(
        model, condition_encoder, device, args.generation_steps
    )
    evaluator = FlowGenerationEvaluator(
        light_evaluator,
        vae,
        normalizer,
        sampler,
        device,
        r_precision_batch_size=args.light_r_precision_batch_size,
        protocol_frames=args.generation_max_frames,
        contact_regions=args.contact_regions,
    )

    runs = []
    for repeat in range(args.repeats):
        seed = args.eval_seed + repeat
        metrics = evaluator.evaluate(loader, seed)
        runs.append(metrics)
        print(
            f"repeat={repeat + 1}/{args.repeats} seed={seed} "
            f"FID={metrics['light_fid']:.4f} R@1/2/3="
            f"{metrics['light_r_precision_top1']:.4f}/"
            f"{metrics['light_r_precision_top2']:.4f}/"
            f"{metrics['light_r_precision_top3']:.4f} "
            f"C-F1={metrics['light_contact_f1']:.4f}",
            flush=True,
        )

    means = {name: float(np.mean([run[name] for run in runs])) for name in runs[0]}
    confidence95 = {
        name: float(
            np.std([run[name] for run in runs]) * 1.96 / math.sqrt(args.repeats)
        )
        for name in runs[0]
    }
    output_path = (
        Path(args.output_json)
        if args.output_json
        else checkpoint_path.with_name(
            f"{checkpoint_path.stem}_light_official_eval.json"
        )
    )
    result = {
        "checkpoint": str(checkpoint_path),
        "dataset": args.dataset,
        "protocol": {
            "source": "LIGHT eval/eval_t2hoi.py",
            "repeats": args.repeats,
            "generation_batch_size": args.generation_batch_size,
            "r_precision_batch_size": args.light_r_precision_batch_size,
            "contact_threshold_m": 0.05,
            "sequence_tail_trim_frames": 4,
            "contact_regions": args.contact_regions,
        },
        "runs": runs,
        "mean": means,
        "confidence95": confidence95,
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"official_light_evaluation={output_path}", flush=True)
    if args.contact_regions:
        for name, _ in LIGHT_CONTACT_REGIONS:
            prefix = f"light_contact_region_{name}"
            print(
                f"contact_region={name} "
                f"P/R/F1={means[f'{prefix}_precision']:.4f}/"
                f"{means[f'{prefix}_recall']:.4f}/"
                f"{means[f'{prefix}_f1']:.4f} "
                f"GT/Pred={means[f'{prefix}_gt_percent']:.4f}/"
                f"{means[f'{prefix}_percent']:.4f}",
                flush=True,
            )


def _configure_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


if __name__ == "__main__":
    main()
