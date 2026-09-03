from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from data import (
    DurationCaptionDataset,
    collate_duration,
    discover_duration_records,
    split_duration_records,
)
from model.hoi_flow.duration import (
    DURATION_CHECKPOINT_VERSION,
    DurationEstimatorHead,
    FrozenTextEncoder,
)


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config", default="configs/duration_estimator.json"
    )
    config_args, _ = config_parser.parse_known_args()
    config_path = Path(config_args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing duration config: {config_path}")
    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.set_defaults(**json.loads(config_path.read_text()))
    parser.add_argument("--dataset", choices=("interact",))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--text-model-path")
    parser.add_argument("--max-text-tokens", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--unit-length", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--text-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--huber-beta-frames", type=float)
    parser.add_argument("--warmup-fraction", type=float)
    parser.add_argument("--minimum-lr-ratio", type=float)
    parser.add_argument("--validation-fraction", type=float)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def encode_caption_cache(
    encoder: FrozenTextEncoder,
    captions: list[str],
    batch_size: int,
) -> dict[str, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}
    for start in range(0, len(captions), batch_size):
        batch = captions[start : start + batch_size]
        embeddings = encoder(batch).float().cpu()
        cache.update(zip(batch, embeddings, strict=True))
        print(
            f"text_cache={min(start + len(batch), len(captions))}/{len(captions)}",
            flush=True,
        )
    return cache


def cached_embeddings(
    captions: list[str],
    cache: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    return torch.stack([cache[caption] for caption in captions]).to(
        device, non_blocking=True
    )


def cosine_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> float:
    if step < warmup_steps:
        return max((step + 1) / max(warmup_steps, 1), minimum_ratio)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps - 1, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return minimum_ratio + (1.0 - minimum_ratio) * cosine


@torch.inference_mode()
def validate(
    head: DurationEstimatorHead,
    loader: DataLoader,
    cache: dict[str, torch.Tensor],
    device: torch.device,
    huber_beta_frames: float,
) -> tuple[float, float]:
    head.eval()
    error_sum = 0.0
    loss_sum = 0.0
    sample_count = 0
    for batch in loader:
        captions = batch["captions"]
        lengths = batch["lengths"].to(device, non_blocking=True).float()
        embeddings = cached_embeddings(captions, cache, device)
        continuous = head(embeddings)
        predicted = head.predict_frames(embeddings).float()
        error_sum += (predicted - lengths).abs().sum().item()
        loss_sum += functional.smooth_l1_loss(
            continuous,
            lengths,
            beta=float(huber_beta_frames),
            reduction="sum",
        ).item()
        sample_count += lengths.numel()
    if sample_count < 1:
        raise RuntimeError("Duration validation loader is empty")
    return error_sum / sample_count, loss_sum / sample_count


def checkpoint_payload(
    head: DurationEstimatorHead,
    args: argparse.Namespace,
    epoch: int,
    validation_mae: float,
) -> dict[str, object]:
    return {
        "schema_version": DURATION_CHECKPOINT_VERSION,
        "head": {
            name: value.detach().cpu() for name, value in head.state_dict().items()
        },
        "epoch": int(epoch),
        "validation_mae_frames": float(validation_mae),
        "config": {
            "dataset": str(args.dataset),
            "text_model_path": str(args.text_model_path),
            "max_text_tokens": int(args.max_text_tokens),
            "embedding_dim": int(head.embedding_dim),
            "hidden_dim": int(args.hidden_dim),
            "unit_length": int(args.unit_length),
            "max_frames": int(args.max_frames),
            "dropout": float(args.dropout),
        },
    }


def main() -> None:
    args = parse_args()
    seed_everything(int(args.seed))
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True) + "\n"
    )

    records = discover_duration_records(
        args.data_root,
        args.dataset,
        split="train",
        max_frames=int(args.max_frames),
    )
    train_records, validation_records = split_duration_records(
        records,
        validation_fraction=float(args.validation_fraction),
        seed=int(args.seed),
    )
    train_lengths = np.asarray([record.length for record in train_records])
    validation_lengths = np.asarray(
        [record.length for record in validation_records]
    )
    median_length = float(np.median(train_lengths))
    median_mae = float(np.abs(validation_lengths - median_length).mean())
    train_dataset = DurationCaptionDataset(
        train_records,
        unit_length=int(args.unit_length),
        max_frames=int(args.max_frames),
        random_caption=True,
        seed=int(args.seed),
    )
    validation_dataset = DurationCaptionDataset(
        validation_records,
        unit_length=int(args.unit_length),
        max_frames=int(args.max_frames),
        random_caption=False,
        seed=int(args.seed),
    )
    loader_generator = torch.Generator().manual_seed(int(args.seed))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        collate_fn=collate_duration,
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        collate_fn=collate_duration,
    )
    captions = sorted(
        {
            caption
            for record in (*train_records, *validation_records)
            for caption in record.captions
        }
    )
    encoder = FrozenTextEncoder(
        args.text_model_path, max_text_tokens=int(args.max_text_tokens)
    ).to(device)
    print(
        f"duration_records=train:{len(train_records)} val:{len(validation_records)} "
        f"captions:{len(captions)} device:{device} "
        f"median_baseline_frames:{median_length:.1f} "
        f"median_baseline_mae:{median_mae:.2f}",
        flush=True,
    )
    cache = encode_caption_cache(encoder, captions, int(args.text_batch_size))
    embedding_dim = encoder.embedding_dim
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    head = DurationEstimatorHead(
        embedding_dim=embedding_dim,
        hidden_dim=int(args.hidden_dim),
        unit_length=int(args.unit_length),
        max_frames=int(args.max_frames),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    total_steps = max(1, int(args.epochs) * len(train_loader))
    warmup_steps = int(total_steps * float(args.warmup_fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_multiplier(
            step,
            total_steps,
            warmup_steps,
            float(args.minimum_lr_ratio),
        ),
    )
    best_mae = float("inf")
    stale_epochs = 0
    for epoch in range(1, int(args.epochs) + 1):
        train_dataset.set_epoch(epoch)
        head.train()
        train_loss = 0.0
        train_samples = 0
        for batch in train_loader:
            captions_batch = batch["captions"]
            lengths = batch["lengths"].to(device, non_blocking=True).float()
            embeddings = cached_embeddings(captions_batch, cache, device)
            predicted = head(embeddings)
            loss = functional.smooth_l1_loss(
                predicted,
                lengths,
                beta=float(args.huber_beta_frames),
            )
            loss = loss / float(args.max_frames)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), float(args.grad_clip))
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * lengths.numel()
            train_samples += lengths.numel()
        validation_mae, validation_loss = validate(
            head,
            validation_loader,
            cache,
            device,
            float(args.huber_beta_frames),
        )
        mean_train_loss = train_loss / max(train_samples, 1)
        print(
            f"epoch={epoch:03d}/{int(args.epochs):03d} "
            f"train_huber={mean_train_loss:.5f} "
            f"val_huber_frames={validation_loss:.2f} "
            f"val_mae_frames={validation_mae:.2f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )
        payload = checkpoint_payload(head, args, epoch, validation_mae)
        torch.save(payload, output_dir / "latest.pt")
        if validation_mae < best_mae:
            best_mae = validation_mae
            stale_epochs = 0
            torch.save(payload, output_dir / "best.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= int(args.early_stop_patience):
                print(
                    f"early_stop=epoch:{epoch} best_val_mae_frames:{best_mae:.2f}",
                    flush=True,
                )
                break
    print(f"duration_checkpoint={output_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
