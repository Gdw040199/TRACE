# Project entry point using the split temporal VAE adapted from MotionHiFlow.
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from data import build_hoi_loader
from model.latent_hoi import SplitTemporalVAE
from train.latent_vae_trainer import LatentVAETrainer


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="configs/latent_vae.json")
    config_args, _ = config_parser.parse_known_args()
    config_path = Path(config_args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    defaults = json.loads(config_path.read_text())

    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.set_defaults(**defaults)
    parser.add_argument("--dataset", choices=("omomo", "behave", "interact"))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--body-latent-dim", type=int)
    parser.add_argument("--hand-latent-dim", type=int)
    parser.add_argument("--object-latent-dim", type=int)
    parser.add_argument("--downsample-levels", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction)
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"))
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validation", action=argparse.BooleanOptionalAction)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--resume-learning-rate", type=float)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_run_metadata(args: argparse.Namespace, train_loader: object) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True) + "\n")
    dataset = getattr(train_loader, "dataset")
    np.savez(output_dir / "normalization.npz", mean=dataset.mean, std=dataset.std)


def loss_weights_from_args(args: argparse.Namespace) -> dict[str, float]:
    return {
        "object_stream_weight": float(args.object_stream_weight),
        "object_geometry_weight": float(args.object_geometry_weight),
        "object_translation_weight": float(args.object_translation_weight),
        "object_rotation_weight": float(args.object_rotation_weight),
        "velocity_weight": float(args.velocity_weight),
        "fk_weight": float(args.fk_weight),
    }


def run_dry_run(
    model: SplitTemporalVAE,
    loader: object,
    device: torch.device,
    beta: float,
    split: str,
) -> None:
    batch = next(iter(loader))
    if not isinstance(batch, dict):
        raise TypeError("The HOI loader must yield a batch dictionary")
    motion, lengths = batch["motion"], batch["lengths"]
    if not isinstance(motion, torch.Tensor) or not isinstance(lengths, torch.Tensor):
        raise TypeError("The HOI batch must contain tensor motion and lengths")
    model.eval()
    with torch.no_grad():
        output = model(motion.to(device), lengths.to(device), sample_posterior=False)
        losses = model.loss(output, beta=beta)
    dataset = getattr(loader, "dataset")
    print(
        f"dry_run={split} samples={len(dataset)} motion={tuple(motion.shape)} "
        f"lengths=[{int(lengths.min())},{int(lengths.max())}] loss={float(losses['total']):.6f}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    print(f"training_dataset={args.dataset}", flush=True)
    train_loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split="train",
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        normalize=args.normalize,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=False,
        seed=args.seed,
    )
    validation_loader = None
    if args.validation:
        validation_loader = build_hoi_loader(
            data_root=args.data_root,
            dataset=args.dataset,
            split="test",
            batch_size=args.batch_size,
            max_frames=args.max_frames,
            normalize=args.normalize,
            num_workers=args.num_workers,
            shuffle=False,
            drop_last=False,
            seed=args.seed,
        )
    save_run_metadata(args, train_loader)
    model = SplitTemporalVAE(
        width=args.width,
        body_latent_dim=args.body_latent_dim,
        hand_latent_dim=args.hand_latent_dim,
        object_latent_dim=args.object_latent_dim,
        downsample_levels=args.downsample_levels,
        dropout=args.dropout,
        loss_weights=loss_weights_from_args(args),
    )
    if args.dry_run:
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
        model = model.to(device)
        model.set_normalization(torch.from_numpy(train_loader.dataset.mean), torch.from_numpy(train_loader.dataset.std))
        run_dry_run(model, train_loader, device, args.beta, "train")
        if validation_loader is not None:
            run_dry_run(model, validation_loader, device, args.beta, "test")
        return
    fid_evaluator = None
    if args.light_fid_checkpoint:
        from evaluation.light_fid import LIGHTReconstructionFID

        fid_device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
        if args.device != "auto":
            fid_device = torch.device(args.device)
        fid_evaluator = LIGHTReconstructionFID(args.light_fid_checkpoint, args.data_root, fid_device)
    else:
        print("light_fid=disabled (set light_fid_checkpoint in the config to enable best_fid.pt)", flush=True)
    video_renderer = None
    if args.render_every_epochs > 0:
        from visualization.training_mesh_renderer import PeriodicMeshRenderer

        video_renderer = PeriodicMeshRenderer(
            args.data_root,
            args.render_smplh_model_path,
            args.device,
            args.render_fit_profile,
            args.render_opengl_backend,
            args.render_fps,
        )
    trainer = LatentVAETrainer(
        model=model,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        beta=args.beta,
        grad_clip=args.grad_clip,
        device=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        motion_mean=torch.from_numpy(train_loader.dataset.mean),
        motion_std=torch.from_numpy(train_loader.dataset.std),
        fid_evaluator=fid_evaluator,
        fid_every_epochs=args.fid_every_epochs,
        render_every_epochs=args.render_every_epochs,
        render_samples=args.render_samples,
        render_max_frames=args.render_max_frames,
        video_renderer=video_renderer,
    )
    if args.resume_checkpoint:
        trainer.load_checkpoint(args.resume_checkpoint, args.resume_learning_rate)
    trainer.fit(train_loader, epochs=args.epochs, validation_loader=validation_loader)


if __name__ == "__main__":
    main()
