# Project evaluation entry point for split temporal VAE reconstruction.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import build_hoi_loader
from data.latent_hoi import SUPPORTED_DATASETS
from evaluation.checkpoint import load_checkpoint_config, load_vae_checkpoint, resolve_device
from metrics import reconstruction_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-root", default="./InterAct")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--light-metrics", action="store_true")
    parser.add_argument("--light-fid-checkpoint")
    parser.add_argument("--light-text-model-path", default="./models/distilbert-base-uncased")
    parser.add_argument("--skip-light-penetration", action="store_true")
    parser.add_argument("--skip-object-vertex-error", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    config = load_checkpoint_config(checkpoint_path)
    dataset_name = args.dataset or str(config["dataset"])
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Checkpoint dataset is unsupported: {dataset_name}")
    device = resolve_device(args.device)
    loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=dataset_name,
        split=args.split,
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        normalize=True,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )
    model = load_vae_checkpoint(checkpoint_path, config, device)
    mean = torch.from_numpy(loader.dataset.mean).to(device)
    std = torch.from_numpy(loader.dataset.std).to(device)
    object_vertex_error = None
    if not args.skip_object_vertex_error:
        from evaluation.object_vertex_error import ObjectVertexError

        object_vertex_error = ObjectVertexError(args.data_root, device)
    object_vertex_error_sum = torch.zeros((), device=device)
    object_vertex_count = 0
    sums: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch in loader:
            motion = batch["motion"]
            lengths = batch["lengths"]
            if not isinstance(motion, torch.Tensor) or not isinstance(lengths, torch.Tensor):
                raise TypeError("Batch must contain tensor motion and lengths")
            motion, lengths = motion.to(device), lengths.to(device)
            output = model(motion, lengths, sample_posterior=False)
            values = model.loss(output, beta=float(config["beta"]))
            values.update(
                reconstruction_metrics(
                    output["reconstruction"].float(), output["target"].float(), lengths,
                    model.layout, mean=mean, std=std,
                )
            )
            if object_vertex_error is not None:
                collections = batch["collections"]
                sequence_names = batch["sequence_names"]
                if not isinstance(collections, list) or not isinstance(sequence_names, list):
                    raise TypeError("Object vertex evaluation requires collections and sequence names")
                raw_prediction = output["reconstruction"].float() * std.view(1, 1, -1) + mean.view(1, 1, -1)
                raw_target = output["target"].float() * std.view(1, 1, -1) + mean.view(1, 1, -1)
                batch_error_sum, batch_vertex_count = object_vertex_error.accumulate(
                    raw_prediction, raw_target, lengths, collections, sequence_names
                )
                object_vertex_error_sum += batch_error_sum
                object_vertex_count += batch_vertex_count
            batch_size = motion.shape[0]
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach().cpu()) * batch_size
            count += batch_size
    if count == 0:
        raise RuntimeError("The evaluation loader produced no samples")
    metrics = {key: value / count for key, value in sums.items()}
    if object_vertex_error is not None:
        metrics["object_vertex_error_cm"] = float((object_vertex_error_sum / max(object_vertex_count, 1) * 100.0).cpu())
    if args.light_metrics:
        from evaluation.light_fid import LIGHTReconstructionFID

        evaluator_checkpoint = args.light_fid_checkpoint or config.get("light_fid_checkpoint")
        if not evaluator_checkpoint:
            raise ValueError("--light-metrics requires --light-fid-checkpoint or light_fid_checkpoint in config.json")
        evaluator = LIGHTReconstructionFID(
            str(evaluator_checkpoint), args.data_root, device, args.light_text_model_path
        )
        metrics.update(
            evaluator.evaluate_all(
                model,
                loader,
                mean,
                std,
                include_matching=True,
                include_penetration=not args.skip_light_penetration,
            )
        )
    payload = {"checkpoint": str(checkpoint_path), "dataset": dataset_name, "split": args.split, "metrics": metrics}
    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"{args.split}_reconstruction_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
