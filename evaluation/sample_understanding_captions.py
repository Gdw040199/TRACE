"""Sample held-out HOI sequences and generate captions for qualitative review.

This entry point intentionally skips retrieval and corpus-level caption metrics.  It
loads the same frozen HOI encoder, bridge, and language adapter as
``evaluation.evaluate_unified_hoi`` and writes a small, deterministic candidate
set that can be inspected before downloading or rendering the corresponding NPZ
archives.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from data.latent_hoi import HOIMotionDataset, collate_hoi_motion
from evaluation.checkpoint import resolve_device
from evaluation.evaluate_unified_hoi import (
    _configure_cuda,
    _default_checkpoint,
    _load_inference_checkpoint,
    _load_unified_model,
)
from model.hoi_language.tasks import format_hoi_question
from model.latent_hoi.temporal import latent_lengths
from train.online_latents import encode_posterior_means


SCHEMA_VERSION = "understanding_caption_candidates_v2"


PREFIX_VARIANTS = {
    "full": (("B+H+O", ("body", "hand", "object")),),
    "progressive": (
        ("T", None),
        ("B", ("body",)),
        ("B+H", ("body", "hand")),
        ("B+H+O", ("body", "hand", "object")),
    ),
    "all": (
        ("T", None),
        ("B", ("body",)),
        ("H", ("hand",)),
        ("O", ("object",)),
        ("B+H", ("body", "hand")),
        ("B+O", ("body", "object")),
        ("H+O", ("hand", "object")),
        ("B+H+O", ("body", "hand", "object")),
    ),
}


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        default="outputs/unified_hoi/interact/llada_caption_v3/config.json",
    )
    config_args, _ = config_parser.parse_known_args()
    config_path = Path(config_args.config)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing unified HOI-language configuration: {config_path}"
        )

    parser = argparse.ArgumentParser(
        parents=[config_parser],
        description=(
            "Randomly sample held-out HOI sequences, run one or more HOI input-"
            "evidence captioning variants, and save predictions plus source "
            "archive paths to JSON."
        ),
    )
    parser.set_defaults(**json.loads(config_path.read_text()))
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-json")
    parser.add_argument("--dataset", choices=("omomo", "behave", "grab", "interact"))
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
    parser.add_argument("--generation-tokens", type=int)
    parser.add_argument("--generation-steps", type=int)
    parser.add_argument("--generation-temperature", type=float)
    parser.add_argument("--generation-cfg-scale", type=float)
    parser.add_argument("--trailing-eos-loss-weight", type=float)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--sample-count",
        type=int,
        default=20,
        help="Number of unique held-out sequences to sample.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=2026,
        help="Seed used only for candidate selection.",
    )
    parser.add_argument(
        "--prefix-set",
        choices=tuple(PREFIX_VARIANTS),
        default="full",
        help=(
            "Caption input variants: full preserves the original B+H+O-only "
            "behavior; progressive evaluates T/B/B+H/B+H+O; all evaluates "
            "the text prior and every non-empty stream subset."
        ),
    )
    return parser.parse_args()


def sample_indices(dataset_size: int, sample_count: int, seed: int) -> list[int]:
    """Return a deterministic, ordered sample without replacement."""

    if dataset_size < 1:
        raise ValueError("Cannot sample from an empty dataset")
    if sample_count < 1:
        raise ValueError("--sample-count must be positive")
    if sample_count > dataset_size:
        raise ValueError(
            f"Requested {sample_count} candidates from only {dataset_size} samples"
        )
    return random.Random(int(seed)).sample(range(dataset_size), int(sample_count))


def main() -> None:
    args = parse_args()
    if args.dataset != "interact":
        print(
            f"warning=qualitative understanding selection is planned for InterAct; "
            f"running requested dataset {args.dataset!r}",
            flush=True,
        )
    _seed_everything(args.seed)
    device = resolve_device(args.device)
    _configure_cuda(device)

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else _default_checkpoint(Path(args.output_dir))
    )
    model, vae, normalizer, task_factory = _load_unified_model(args, device)
    _load_inference_checkpoint(model, checkpoint_path, device)

    dataset = HOIMotionDataset(
        data_root=args.data_root,
        dataset=args.dataset,
        split="test",
        max_frames=args.max_frames,
        normalize=True,
        seed=args.seed,
        random_crop=False,
        random_caption=False,
    )
    selected_indices = sample_indices(
        len(dataset), args.sample_count, args.sample_seed
    )
    selected = Subset(dataset, selected_indices)
    loader = DataLoader(
        selected,
        batch_size=min(int(args.eval_batch_size), int(args.sample_count)),
        shuffle=False,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        persistent_workers=int(args.num_workers) > 0,
        collate_fn=collate_hoi_motion,
    )

    index_by_archive = {
        str(dataset.samples[index]): (rank, index)
        for rank, index in enumerate(selected_indices)
    }
    records: list[dict[str, object]] = []
    progress = tqdm(
        loader,
        desc="understanding-candidates",
        unit="batch",
        dynamic_ncols=True,
    )
    with torch.inference_mode():
        for batch in progress:
            instructions = task_factory.caption_instructions(batch)
            prompts = [
                format_hoi_question(item.object_category, item.prompt)
                for item in instructions
            ]
            normalized, stream_lengths = _encoded_hoi(
                vae, normalizer, batch, device
            )
            predictions_by_variant: dict[str, list[str]] = {}
            for label, enabled_streams in PREFIX_VARIANTS[args.prefix_set]:
                prefix = (
                    None
                    if enabled_streams is None
                    else model.encode_prefix(
                        normalized,
                        stream_lengths,
                        enabled_streams=enabled_streams,
                    )
                )
                predictions_by_variant[label] = model.language.generate_answers(
                    prompts,
                    prefix,
                    generation_tokens=args.generation_tokens,
                    generation_steps=args.generation_steps,
                    temperature=args.generation_temperature,
                    cfg_scale=args.generation_cfg_scale,
                )
            batch_records = _candidate_records(
                batch=batch,
                instructions=instructions,
                prompts=prompts,
                predictions_by_variant=predictions_by_variant,
                index_by_archive=index_by_archive,
                data_root=Path(args.data_root),
            )
            records.extend(batch_records)
            progress.set_postfix(samples=len(records))

    records.sort(key=lambda item: int(item["selection_rank"]))
    collection_counts = Counter(str(item["collection"]) for item in records)
    result = {
        "schema_version": SCHEMA_VERSION,
        "task": "input_evidence_hoi_to_text_captioning",
        "config": str(Path(args.config)),
        "checkpoint": str(checkpoint_path),
        "dataset": args.dataset,
        "split": "test",
        "sample_count": len(records),
        "test_set_size": len(dataset),
        "sample_seed": int(args.sample_seed),
        "generation_seed": int(args.seed),
        "prefix_set": args.prefix_set,
        "prefix_variants": [
            {
                "label": label,
                "enabled_streams": (
                    [] if enabled_streams is None else list(enabled_streams)
                ),
                "use_hoi_prefix": enabled_streams is not None,
            }
            for label, enabled_streams in PREFIX_VARIANTS[args.prefix_set]
        ],
        "collection_counts": dict(sorted(collection_counts.items())),
        "generation": {
            "tokens": int(args.generation_tokens),
            "steps": int(args.generation_steps),
            "temperature": float(args.generation_temperature),
            "cfg_scale": float(args.generation_cfg_scale),
        },
        "records": records,
    }
    output_path = (
        Path(args.output_json)
        if args.output_json
        else Path(args.output_dir) / "understanding_candidates_20.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"understanding_candidates={output_path}", flush=True)
    print(
        f"samples={len(records)} test_set={len(dataset)} "
        f"collections={dict(sorted(collection_counts.items()))}",
        flush=True,
    )


def _encoded_hoi(
    vae: object,
    normalizer: object,
    batch: dict[str, object],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    motion = _tensor(batch, "motion").to(device, non_blocking=True)
    lengths = _tensor(batch, "lengths").to(device, non_blocking=True).long()
    latents = encode_posterior_means(vae, motion)
    normalized = normalizer.normalize(latents)
    stream_lengths = latent_lengths(lengths, vae.downsample_levels)
    return normalized, stream_lengths


def _candidate_records(
    batch: dict[str, object],
    instructions: list[object],
    prompts: list[str],
    predictions_by_variant: dict[str, list[str]],
    index_by_archive: dict[str, tuple[int, int]],
    data_root: Path,
) -> list[dict[str, object]]:
    names = _strings(batch, "sequence_names")
    collections = _strings(batch, "collections")
    archives = _strings(batch, "archive_paths")
    lengths = _tensor(batch, "lengths").tolist()
    primary_captions = _strings(batch, "captions")
    options = batch.get("caption_options")
    if not isinstance(options, list) or len(options) != len(names):
        options = [(caption,) for caption in primary_captions]

    records = []
    for position, (name, collection, archive, length, instruction, prompt) in enumerate(
        zip(
            names,
            collections,
            archives,
            lengths,
            instructions,
            prompts,
            strict=True,
        )
    ):
        references = [
            str(item)
            for item in options[position]
            if isinstance(item, str) and item.strip()
        ]
        if not references:
            references = [primary_captions[position]]
        rank, dataset_index = index_by_archive[archive]
        variant_predictions = {
            label: predictions[position]
            for label, predictions in predictions_by_variant.items()
        }
        full_prediction = variant_predictions.get("B+H+O")
        if full_prediction is None:
            full_prediction = list(variant_predictions.values())[-1]
        records.append(
            {
                "selection_rank": int(rank),
                "dataset_index": int(dataset_index),
                "sequence_name": name,
                "collection": collection,
                "object_category": str(instruction.object_category),
                "length_frames": int(length),
                "prompt": prompt,
                # Keep the original fields as aliases for downstream tools that
                # expect the full-HOI result from schema v1.
                "prediction": full_prediction,
                "prediction_words": _word_count(full_prediction),
                "predictions": variant_predictions,
                "prediction_words_by_variant": {
                    label: _word_count(prediction)
                    for label, prediction in variant_predictions.items()
                },
                "reference": references[0],
                "reference_words": _word_count(references[0]),
                "references": references,
                "archive_path": archive,
                "archive_relative_to_data_root": _relative_path(archive, data_root),
            }
        )
    return records


def _relative_path(path: str, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return path


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _tensor(batch: dict[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Candidate batch requires tensor {name}")
    return value


def _strings(batch: dict[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"Candidate batch requires string list {name}")
    return [str(item) for item in value]


if __name__ == "__main__":
    main()
