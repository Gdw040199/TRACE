# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/sample/generate.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.latent_hoi import HOIMotionDataset, SUPPORTED_DATASETS
from evaluation.checkpoint import load_checkpoint_config, load_vae_checkpoint, resolve_device
from metrics import reconstruction_metrics
from visualization.training_mesh_renderer import PeriodicMeshRenderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-root", default="./InterAct")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--output-dir")
    parser.add_argument("--render-mode", choices=("skeleton", "mesh"), default="skeleton")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smplh-model-path", default="./models")
    parser.add_argument("--fit-profile", choices=("fast", "light"), default="fast")
    parser.add_argument("--opengl-backend", default="egl")
    return parser.parse_args()


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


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
    dataset = HOIMotionDataset(
        data_root=args.data_root,
        dataset=dataset_name,
        split=args.split,
        max_frames=args.max_frames,
        normalize=True,
    )
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"sample_index={args.sample_index} is outside [0, {len(dataset) - 1}]")
    item = dataset[args.sample_index]
    motion = item["motion"]
    length = int(item["length"])
    if not isinstance(motion, torch.Tensor):
        raise TypeError("Dataset returned a non-tensor motion sequence")
    model = load_vae_checkpoint(checkpoint_path, config, device)
    with torch.no_grad():
        output = model(motion.unsqueeze(0).to(device), torch.tensor([length], device=device), sample_posterior=False)
    target_normalized = output["target"][0, :length].detach().cpu()
    reconstruction_normalized = output["reconstruction"][0, :length].detach().cpu()
    mean = torch.from_numpy(dataset.mean)
    std = torch.from_numpy(dataset.std)
    metrics = reconstruction_metrics(
        reconstruction_normalized.unsqueeze(0),
        target_normalized.unsqueeze(0),
        torch.tensor([length]),
        model.layout,
        mean=mean,
        std=std,
    )
    target = (target_normalized * std + mean).numpy()
    reconstruction = (reconstruction_normalized * std + mean).numpy()
    sequence_name = str(item["sequence_name"])
    output_root = Path(args.output_dir) if args.output_dir else checkpoint_path.parent / "visualizations"
    output_dir = output_root / f"{args.sample_index:05d}_{_safe_name(sequence_name)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "reconstruction.npz",
        target=target,
        reconstruction=reconstruction,
        length=length,
        sequence_name=sequence_name,
    )
    metadata = {
        "checkpoint": str(checkpoint_path),
        "dataset": dataset_name,
        "split": args.split,
        "sample_index": args.sample_index,
        "sequence_name": sequence_name,
        "collection": str(item["collection"]),
        "archive_path": str(item["archive_path"]),
        "metrics": {key: float(value.cpu()) for key, value in metrics.items()},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    if args.render_mode == "skeleton":
        from visualization.skeleton_renderer import render_skeleton_comparison
        video_path = render_skeleton_comparison(target, reconstruction, output_dir / "comparison.mp4", fps=args.fps)
    else:
        renderer = PeriodicMeshRenderer(
            args.data_root, args.smplh_model_path, args.device,
            args.fit_profile, args.opengl_backend, args.fps,
        )
        video_path = renderer.render(
            target, reconstruction, str(item["collection"]), sequence_name,
            output_dir / "comparison_mesh.mp4",
        )
    print(f"metrics={output_dir / 'metrics.json'}", flush=True)
    print(f"motion={output_dir / 'reconstruction.npz'}", flush=True)
    print(f"video={video_path}", flush=True)


if __name__ == "__main__":
    main()
