"""Benchmark end-to-end TRACE generation without evaluation or rendering.

The timed region includes condition encoding, latent-flow sampling, VAE decoding,
and denormalization. Data loading, checkpoint loading, disk I/O, metrics, and
rendering are excluded. The default protocol mirrors LIGHT's reported runtime
shape: 64 sequences with 300 frames each.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any

import torch

from data import build_hoi_loader
from inference.direct_flow import FrozenDirectFlowGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark TRACE condition encoding + sampling + VAE decoding."
    )
    parser.add_argument("--config", default="configs/any_stream_flow.json")
    parser.add_argument("--checkpoint")
    parser.add_argument("--vae-checkpoint")
    parser.add_argument("--latent-statistics")
    parser.add_argument("--data-root")
    parser.add_argument("--dataset", choices=("interact", "behave", "omomo"))
    parser.add_argument("--text-model-path")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--output-json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_positive_args(args)
    config_path = Path(args.config)
    config = _load_json(config_path)
    device = _resolve_device(args.device)
    dtype, autocast_enabled = _resolve_dtype(args.dtype, device)

    checkpoint = _path_option(
        args.checkpoint,
        Path(str(config["output_dir"])) / "best_fid.pt",
    )
    vae_checkpoint = _path_option(
        args.vae_checkpoint,
        Path(str(config["vae_checkpoint"])),
    )
    statistics_path = args.latent_statistics or config.get("latent_statistics")
    data_root = args.data_root or str(config["data_root"])
    dataset = args.dataset or str(config["dataset"])
    text_model_path = args.text_model_path or str(config["text_model_path"])

    runtime = FrozenDirectFlowGenerator.load(
        checkpoint_path=checkpoint,
        vae_checkpoint=vae_checkpoint,
        statistics_path=statistics_path,
        text_model_path=text_model_path,
        flow_config=config,
        device=device,
        steps=args.steps,
    )
    captions, obj_bps = _benchmark_batch(
        data_root=data_root,
        dataset=dataset,
        batch_size=args.batch_size,
        frames=args.frames,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    frame_lengths = torch.full((args.batch_size,), args.frames, dtype=torch.long)

    for index in range(args.warmup):
        _generate_once(
            runtime,
            captions,
            obj_bps,
            frame_lengths,
            args.seed + index,
            device,
            dtype,
            autocast_enabled,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elapsed: list[float] = []
    output_shape: tuple[int, ...] | None = None
    for index in range(args.repeats):
        seconds, output_shape = _generate_once(
            runtime,
            captions,
            obj_bps,
            frame_lengths,
            args.seed + args.warmup + index,
            device,
            dtype,
            autocast_enabled,
        )
        elapsed.append(seconds)

    mean_seconds = statistics_mean(elapsed)
    std_seconds = statistics.pstdev(elapsed) if len(elapsed) > 1 else 0.0
    median_seconds = statistics.median(elapsed)
    peak_memory_gib = (
        torch.cuda.max_memory_allocated(device) / 1024**3
        if device.type == "cuda"
        else None
    )
    result = {
        "schema_version": "trace_runtime_v1",
        "method": "TRACE",
        "checkpoint": str(checkpoint),
        "vae_checkpoint": str(vae_checkpoint),
        "latent_statistics": str(runtime.statistics_path),
        "dataset": dataset,
        "hardware": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "dtype": args.dtype,
        },
        "protocol": {
            "batch_size": args.batch_size,
            "frames": args.frames,
            "sampling_steps": args.steps,
            "model_forward_evaluations": args.steps,
            "warmup_batches": args.warmup,
            "timed_batches": args.repeats,
            "includes": [
                "condition_encoding",
                "latent_flow_sampling",
                "vae_decoding",
                "denormalization",
            ],
            "excludes": ["data_loading", "checkpoint_loading", "metrics", "disk_io", "rendering"],
        },
        "latency_seconds": {
            "per_batch_mean": mean_seconds,
            "per_batch_std": std_seconds,
            "per_batch_median": median_seconds,
            "per_sequence_mean": mean_seconds / args.batch_size,
            "per_frame_mean": mean_seconds / (args.batch_size * args.frames),
            "all_batches": elapsed,
        },
        "peak_memory_gib": peak_memory_gib,
        "output_shape": list(output_shape or ()),
    }
    print(
        " ".join(
            (
                f"method=TRACE",
                f"gpu={result['hardware']['gpu']}",
                f"batch={args.batch_size}",
                f"frames={args.frames}",
                f"steps={args.steps}",
                f"time_batch={mean_seconds:.4f}s",
                f"std={std_seconds:.4f}s",
                f"time_sequence={mean_seconds / args.batch_size:.6f}s",
                f"peak_gib={peak_memory_gib:.3f}" if peak_memory_gib is not None else "peak_gib=n/a",
            )
        ),
        flush=True,
    )
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"runtime_json={output_path}", flush=True)


def _generate_once(
    runtime: FrozenDirectFlowGenerator,
    captions: list[str],
    obj_bps: torch.Tensor,
    frame_lengths: torch.Tensor,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    autocast_enabled: bool,
) -> tuple[float, tuple[int, ...]]:
    generator = runtime.make_generator(seed)
    _synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=autocast_enabled,
    ):
        motion = runtime.generate(captions, obj_bps, frame_lengths, generator)
    _synchronize(device)
    return time.perf_counter() - started, tuple(motion.shape)


def _benchmark_batch(
    data_root: str,
    dataset: str,
    batch_size: int,
    frames: int,
    num_workers: int,
    seed: int,
) -> tuple[list[str], torch.Tensor]:
    loader = build_hoi_loader(
        data_root=data_root,
        dataset=dataset,
        split="test",
        batch_size=batch_size,
        max_frames=frames,
        normalize=False,
        num_workers=num_workers,
        shuffle=False,
        drop_last=True,
        seed=seed,
        random_crop=False,
        random_caption=False,
        load_obj_bps=True,
    )
    try:
        batch = next(iter(loader))
    except StopIteration as error:
        raise RuntimeError(
            f"The {dataset} test split has fewer than {batch_size} samples"
        ) from error
    captions = batch.get("captions")
    obj_bps = batch.get("obj_bps")
    if not isinstance(captions, list) or len(captions) != batch_size:
        raise RuntimeError("Benchmark batch does not contain the requested captions")
    if not isinstance(obj_bps, torch.Tensor) or obj_bps.shape[0] != batch_size:
        raise RuntimeError("Benchmark batch does not contain the requested object BPS")
    return [str(item) for item in captions], obj_bps


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _resolve_dtype(name: str, device: torch.device) -> tuple[torch.dtype, bool]:
    if name == "fp32":
        return torch.float32, False
    if device.type != "cuda":
        raise ValueError(f"{name} autocast requires CUDA")
    if name == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected CUDA device does not support BF16")
        return torch.bfloat16, True
    return torch.float16, True


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark configuration: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Benchmark configuration must be a JSON object: {path}")
    return payload


def _path_option(value: str | None, default: Path) -> Path:
    path = Path(value) if value else default
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark checkpoint: {path}")
    return path


def _validate_positive_args(args: argparse.Namespace) -> None:
    for name in ("batch_size", "frames", "steps", "repeats"):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0 or args.num_workers < 0:
        raise ValueError("--warmup and --num-workers cannot be negative")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def statistics_mean(values: list[float]) -> float:
    if not values:
        raise ValueError("At least one timed batch is required")
    return statistics.fmean(values)


if __name__ == "__main__":
    main()
