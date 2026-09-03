# Reuses LIGHT's official Text2HOI protocol and paired metrics for four trained paths.
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import torch

from data import build_hoi_loader
from geometry import rotation_6d_to_matrix
from evaluation.any_stream import (
    AnyStreamConditionalEvaluator,
    AnyStreamGenerationSampler,
    stream_feature_slice,
)
from evaluation.checkpoint import resolve_device
from evaluation.flow_generation import (
    DirectCouplingGenerationSampler,
    FlowGenerationEvaluator,
)
from evaluation.light_fid import LIGHTReconstructionFID
from model.hoi_flow import (
    ANY_STREAM_TASKS,
    AnyStreamTask,
    HOIConditionEncoder,
    STREAMS,
    TriStreamCouplingDiT,
)
from model.latent_hoi import SplitTemporalVAE
from model.latent_hoi.layout import HOIStreamLayout
from train.online_latents import StreamLatentNormalizer
from train.unified_hoi_setup import load_flow_statistics, load_frozen_vae


TASK_NAMES = tuple(task.name for task in ANY_STREAM_TASKS)
LIGHT_LAYOUT = HOIStreamLayout()
SINGLE_MISSING_TASK_NAMES = tuple(
    task.name for task in ANY_STREAM_TASKS if len(task.observed_streams) == len(STREAMS) - 1
)


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="configs/any_stream_flow.json")
    config_args, _ = config_parser.parse_known_args()
    config = json.loads(Path(config_args.config).read_text())
    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.set_defaults(**config)
    parser.add_argument(
        "--dataset",
        choices=("omomo", "behave", "grab", "interact"),
        default=config.get("dataset"),
        help=(
            "Dataset or InterAct source subset to export. For example, use "
            "'grab' with an InterAct-trained checkpoint to export only GRAB test."
        ),
    )
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--task",
        choices=("single_missing", "all", *TASK_NAMES),
        default="single_missing",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output-json")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--generation-batch-size", type=int)
    parser.add_argument("--generation-steps", type=int)
    parser.add_argument("--light-r-precision-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-conditional-physical-metrics", action="store_true")
    parser.add_argument("--render-count", type=int, default=0)
    parser.add_argument("--render-dir")
    parser.add_argument("--render-max-frames", type=int)
    parser.add_argument("--render-smplh-model-path")
    parser.add_argument("--render-fit-profile", choices=("fast", "light"))
    parser.add_argument("--render-opengl-backend")
    parser.add_argument("--render-fps", type=int)
    parser.add_argument(
        "--export-npz-dir",
        help="Export one reconstructable text-to-HOI NPZ per test sequence.",
    )
    parser.add_argument(
        "--export-any-stream-dir",
        help=(
            "Export paired qualitative packages containing ground truth and all "
            "three single-missing Any-Stream predictions for the same test sample."
        ),
    )
    parser.add_argument(
        "--export-start-index",
        type=int,
        default=0,
        help="Zero-based split index at which paired qualitative export begins.",
    )
    parser.add_argument(
        "--export-sequence-name",
        action="append",
        help=(
            "Exact sequence name to export. May be repeated; when present, split "
            "indices not matching one of these names are skipped."
        ),
    )
    parser.add_argument(
        "--export-sample-key",
        action="append",
        help=(
            "Exact canonical sample-folder key to export for --export-npz-dir "
            "(for example, s4_phone_call_1_0). May be repeated."
        ),
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip metric evaluation after exporting prediction archives.",
    )
    parser.add_argument(
        "--export-count",
        type=int,
        default=0,
        help=(
            "Maximum archives/packages to export. Zero exports the complete split "
            "for --export-npz-dir; paired Any-Stream export requires a positive value."
        ),
    )
    parser.add_argument("--export-fps", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("Any-Stream evaluation requires at least one repeat")
    if args.render_count < 0:
        raise ValueError("render_count cannot be negative")
    if args.export_count < 0:
        raise ValueError("export_count cannot be negative")
    if args.export_start_index < 0:
        raise ValueError("export_start_index cannot be negative")
    if args.export_any_stream_dir and args.export_count < 1:
        raise ValueError(
            "--export-any-stream-dir requires a positive --export-count to avoid "
            "accidentally sampling the complete split three times"
        )
    if args.export_only and not (
        args.export_npz_dir or args.export_any_stream_dir
    ):
        raise ValueError(
            "--export-only requires --export-npz-dir or --export-any-stream-dir"
        )
    device = resolve_device(args.device)
    _configure_cuda(device)
    checkpoint_path = Path(
        args.checkpoint or Path(args.output_dir) / "best_joint.pt"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Any-Stream checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("training_mode") != "any_stream_joint_flow":
        raise ValueError(
            f"Expected any_stream_joint_flow checkpoint: {checkpoint_path}"
        )
    if int(checkpoint.get("any_stream_schema_version", -1)) != 2:
        raise ValueError(
            "This evaluator requires the mask-routed four-task Any-Stream schema; "
            "the selected checkpoint was produced by the retired seven-path model"
        )
    model_state = checkpoint.get("model")
    condition_state = checkpoint.get("condition_encoder")
    if not isinstance(model_state, Mapping) or not isinstance(condition_state, Mapping):
        raise ValueError("Any-Stream checkpoint lacks model or condition-encoder state")

    statistics, statistics_path = load_flow_statistics(
        checkpoint_path,
        args.latent_statistics,
    )
    latent_dims = {
        name: int(torch.as_tensor(statistics[name]["mean"]).numel()) for name in STREAMS
    }
    vae = load_frozen_vae(args.vae_checkpoint, device)
    model = TriStreamCouplingDiT(
        latent_dims,
        hidden_size=args.hidden_size,
        heads=args.heads,
        layers=args.layers,
        num_experts=args.num_experts,
        top_experts=args.top_experts,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        any_stream_conditioning=True,
        completion_adapter_dim=args.completion_adapter_dim,
    ).to(device)
    condition_encoder = HOIConditionEncoder(
        args.text_model_path,
        hidden_size=args.hidden_size,
        bps_dim=_checkpoint_bps_dim(condition_state),
        max_text_tokens=args.max_text_tokens,
        freeze_text=args.freeze_text,
    ).to(device)
    model.load_state_dict(model_state, strict=True)
    condition_encoder.load_state_dict(condition_state, strict=True)
    del checkpoint
    for module in (model, condition_encoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        module.eval()

    normalizer = StreamLatentNormalizer(statistics, device)
    loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split=args.split,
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
    full_evaluator = _build_full_evaluator(
        args,
        model,
        condition_encoder,
        vae,
        normalizer,
        device,
    )
    penetration = (
        None if args.no_conditional_physical_metrics else full_evaluator.penetration
    )
    conditional_sampler = AnyStreamGenerationSampler(
        model,
        condition_encoder,
        vae,
        normalizer,
        device,
        args.generation_steps,
    )
    conditional_evaluator = AnyStreamConditionalEvaluator(
        conditional_sampler,
        device,
        penetration=penetration,
        protocol_frames=args.generation_max_frames,
    )
    if args.task == "all":
        requested_tasks = TASK_NAMES
    elif args.task == "single_missing":
        requested_tasks = SINGLE_MISSING_TASK_NAMES
    else:
        requested_tasks = (args.task,)
    conditional_tasks = tuple(name for name in requested_tasks if name != "text_to_hoi")

    if args.export_npz_dir:
        _export_text_to_hoi_archives(
            args,
            loader,
            full_evaluator,
            checkpoint_path,
        )
    if args.export_any_stream_dir:
        _export_any_stream_qualitative_archives(
            args,
            loader,
            conditional_sampler,
            checkpoint_path,
        )
    if args.export_only:
        return

    runs: list[dict[str, dict[str, float]]] = []
    for repeat in range(args.repeats):
        seed = args.eval_seed + repeat
        run: dict[str, dict[str, float]] = {}
        if "text_to_hoi" in requested_tasks:
            run["text_to_hoi"] = full_evaluator.evaluate(loader, seed)
            _print_full(repeat, args.repeats, seed, run["text_to_hoi"])
        if conditional_tasks:
            conditional = conditional_evaluator.evaluate_many(
                loader,
                conditional_tasks,
                seed,
            )
            run.update(conditional)
            for task_name in conditional_tasks:
                _print_conditional(
                    repeat,
                    args.repeats,
                    seed + TASK_NAMES.index(task_name),
                    task_name,
                    conditional[task_name],
                )
        runs.append(run)

    means, confidence95 = _summarize_runs(runs, requested_tasks)
    output_path = Path(
        args.output_json
        or checkpoint_path.with_name(f"{checkpoint_path.stem}_any_stream_eval.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "checkpoint": str(checkpoint_path),
        "statistics": str(statistics_path),
        "dataset": args.dataset,
        "split": args.split,
        "protocol": {
            "tasks": list(requested_tasks),
            "repeats": args.repeats,
            "generation_steps": args.generation_steps,
            "generation_batch_size": args.generation_batch_size,
            "paired_conditions": True,
            "conditional_physical_metrics": not args.no_conditional_physical_metrics,
            "conditional_metric_protocol": {
                "body": [
                    "body_root_relative_mpjpe_mm",
                    "root_translation_error_mm",
                ],
                "hand": ["hand_jpe_mm"],
                "object": ["object_center_error_m", "object_v2v_error_m"],
                "contact": {
                    "frame_event": "either OMOMO hand anchor contacts the object",
                    "hand_joint_indices": [28, 43],
                    "threshold_m": 0.05,
                    "metrics": [
                        "contact_precision",
                        "contact_recall",
                        "contact_accuracy",
                        "contact_f1",
                        "contact_percent",
                    ],
                    "omitted_when_hand_and_object_are_both_observed": True,
                },
            },
            "sample_selection": "single sample per repeat; no best-of-k selection",
            "task_seed_offsets": {
                name: TASK_NAMES.index(name) for name in requested_tasks
            },
            "checkpoint_selection": "full_text_to_hoi_fid",
        },
        "runs": runs,
        "mean": means,
        "confidence95": confidence95,
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"any_stream_evaluation={output_path}", flush=True)
    if args.render_count > 0:
        _render_tasks(
            args,
            requested_tasks,
            loader,
            full_evaluator,
            conditional_evaluator,
            checkpoint_path,
            device,
        )


def _build_full_evaluator(
    args: argparse.Namespace,
    model: TriStreamCouplingDiT,
    condition_encoder: HOIConditionEncoder,
    vae: SplitTemporalVAE,
    normalizer: StreamLatentNormalizer,
    device: torch.device,
) -> FlowGenerationEvaluator:
    light_evaluator = LIGHTReconstructionFID(
        args.light_fid_checkpoint,
        args.data_root,
        device,
        args.light_text_model_path,
    )
    sampler = DirectCouplingGenerationSampler(
        model,
        condition_encoder,
        device,
        args.generation_steps,
    )
    return FlowGenerationEvaluator(
        light_evaluator,
        vae,
        normalizer,
        sampler,
        device,
        r_precision_batch_size=args.light_r_precision_batch_size,
        protocol_frames=args.generation_max_frames,
    )


def _export_text_to_hoi_archives(
    args: argparse.Namespace,
    loader: Iterable[Mapping[str, object]],
    evaluator: FlowGenerationEvaluator,
    checkpoint_path: Path,
) -> None:
    output_dir = Path(args.export_npz_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device=evaluator.device).manual_seed(int(args.eval_seed))
    mesh_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    exported: list[dict[str, object]] = []
    requested_sample_keys = {
        str(value)
        for value in (getattr(args, "export_sample_key", None) or ())
        if str(value)
    }

    for batch in loader:
        _, prediction, lengths = evaluator._generate(batch, generator)
        captions = _required_string_list(batch, "captions")
        collections = _required_string_list(batch, "collections")
        sequence_names = _required_string_list(batch, "sequence_names")
        archive_paths = _required_string_list(batch, "archive_paths")
        object_points = _required_tensor(batch, "object_points").detach().cpu().numpy()
        obj_bps_value = batch.get("obj_bps")
        obj_bps = (
            obj_bps_value.detach().cpu().numpy()
            if isinstance(obj_bps_value, torch.Tensor)
            else None
        )

        for index in range(prediction.shape[0]):
            if args.export_count and len(exported) >= args.export_count:
                break
            length = int(lengths[index].item())
            motion = prediction[index, :length].detach().cpu().numpy().astype(
                np.float32, copy=False
            )
            collection = collections[index]
            sequence_name = sequence_names[index]
            sample_key = Path(archive_paths[index]).parent.name
            if requested_sample_keys and sample_key not in requested_sample_keys:
                continue
            object_name = sequence_name.rsplit("_", 1)[-1]
            canonical_vertices, object_faces = _object_mesh(
                Path(args.data_root),
                collection,
                sequence_name,
                mesh_cache,
            )
            rotation_6d = motion[
                :, LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end
            ]
            translation = motion[
                :, LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
            ]
            rotations = (
                rotation_6d_to_matrix(torch.from_numpy(rotation_6d).float())
                .cpu()
                .numpy()
            )
            transformed_vertices = (
                np.matmul(
                    canonical_vertices[None],
                    np.transpose(rotations, (0, 2, 1)),
                )
                + translation[:, None, :]
            ).astype(np.float32, copy=False)
            human_joints = motion[:, :156].reshape(length, 52, 3)
            safe_name = _safe_filename(sample_key)
            archive_path = output_dir / f"{len(exported):04d}_{safe_name}.npz"
            values: dict[str, object] = {
                "motion": motion,
                "length": np.asarray(length, dtype=np.int64),
                "human_joints": human_joints,
                "sequence_name": np.asarray(sequence_name),
                "seq_name": np.asarray(sequence_name),
                "sample_key": np.asarray(sample_key),
                "collection": np.asarray(collection),
                "object_name": np.asarray(object_name),
                "caption": np.asarray(captions[index]),
                "text": np.asarray(captions[index]),
                "obj_points": np.asarray(object_points[index], dtype=np.float32),
                "canonical_object_vertices": canonical_vertices,
                "object_faces": object_faces,
                "object_rotation_6d": rotation_6d,
                "object_translation": translation,
                "object_vertices": transformed_vertices,
                "frame_ids": np.arange(length, dtype=np.int32),
                "fps": np.asarray(args.export_fps, dtype=np.float32),
                "units": np.asarray("m"),
                "up_axis": np.asarray("Y"),
                "format_version": np.asarray("joint_hoi_prediction_v1"),
                "checkpoint": np.asarray(str(checkpoint_path)),
                "seed": np.asarray(args.eval_seed, dtype=np.int64),
                "steps": np.asarray(args.generation_steps, dtype=np.int64),
            }
            if obj_bps is not None:
                values["obj_bps"] = np.asarray(obj_bps[index], dtype=np.float32)
            np.savez_compressed(archive_path, **values)
            exported.append(
                {
                    "index": len(exported),
                    "path": str(archive_path),
                    "sequence_name": sequence_name,
                    "sample_key": sample_key,
                    "collection": collection,
                    "caption": captions[index],
                    "length": length,
                }
            )
            print(
                f"exported_npz={len(exported)} sequence={sequence_name} "
                f"frames={length} path={archive_path}",
                flush=True,
            )
        if args.export_count and len(exported) >= args.export_count:
            break

    if requested_sample_keys:
        found_sample_keys = {str(record["sample_key"]) for record in exported}
        missing_sample_keys = sorted(requested_sample_keys.difference(found_sample_keys))
        if missing_sample_keys:
            raise ValueError(
                "Requested text-to-HOI sample keys were not found: "
                + ", ".join(missing_sample_keys)
            )

    manifest_path = output_dir / "manifest.json"
    manifest = {
        "checkpoint": str(checkpoint_path),
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.eval_seed,
        "generation_steps": args.generation_steps,
        "requested_sample_keys": sorted(requested_sample_keys),
        "count": len(exported),
        "archives": exported,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"prediction_archives={output_dir} count={len(exported)} "
        f"manifest={manifest_path}",
        flush=True,
    )


def _export_any_stream_qualitative_archives(
    args: argparse.Namespace,
    loader: Iterable[Mapping[str, object]],
    sampler: AnyStreamGenerationSampler,
    checkpoint_path: Path,
) -> None:
    """Export synchronized GT and three completion routes for paper figures.

    Every package is generated from one prepared batch item.  Its per-task seed is
    a pure function of the global split index, so exporting a sample alone produces
    exactly the same archive as exporting it among a larger candidate set.
    """

    output_dir = Path(args.export_any_stream_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_names = {
        str(value) for value in (args.export_sequence_name or ()) if str(value)
    }
    tasks = tuple(task for task in ANY_STREAM_TASKS if task.observed_streams)
    mesh_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    packages: list[dict[str, object]] = []
    split_index = 0

    for batch in loader:
        captions = _required_string_list(batch, "captions")
        collections = _required_string_list(batch, "collections")
        sequence_names = _required_string_list(batch, "sequence_names")
        archive_paths = _required_string_list(batch, "archive_paths")
        if not (
            len(captions)
            == len(collections)
            == len(sequence_names)
            == len(archive_paths)
        ):
            raise ValueError("Any-Stream export metadata has inconsistent batch sizes")

        for batch_index, sequence_name in enumerate(sequence_names):
            current_split_index = split_index
            split_index += 1
            if current_split_index < int(args.export_start_index):
                continue
            if requested_names and sequence_name not in requested_names:
                continue
            if len(packages) >= int(args.export_count):
                break

            single = _single_item_batch(batch, batch_index, len(sequence_names))
            prepared = sampler.prepare(single)
            length = int(prepared.frame_lengths[0].item())
            target = (
                prepared.target[0, :length]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            collection = collections[batch_index]
            sample_key = Path(archive_paths[batch_index]).parent.name
            object_name = sequence_name.rsplit("_", 1)[-1]
            canonical_vertices, object_faces = _object_mesh(
                Path(args.data_root),
                collection,
                sequence_name,
                mesh_cache,
            )
            object_points = (
                _required_tensor(single, "object_points")[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            obj_bps_value = single.get("obj_bps")
            obj_bps = (
                obj_bps_value[0].detach().cpu().numpy().astype(np.float32, copy=False)
                if isinstance(obj_bps_value, torch.Tensor)
                else None
            )
            package_name = (
                f"{current_split_index:05d}_{_safe_filename(sample_key)}"
            )
            package_dir = output_dir / package_name
            package_dir.mkdir(parents=True, exist_ok=True)

            common = {
                "collection": collection,
                "sequence_name": sequence_name,
                "sample_key": sample_key,
                "object_name": object_name,
                "caption": captions[batch_index],
                "split_index": current_split_index,
                "checkpoint": checkpoint_path,
                "fps": float(args.export_fps),
                "steps": int(args.generation_steps),
                "object_points": object_points,
                "obj_bps": obj_bps,
                "canonical_vertices": canonical_vertices,
                "object_faces": object_faces,
            }
            gt_path = package_dir / "ground_truth.npz"
            np.savez_compressed(
                gt_path,
                **_qualitative_archive_values(
                    target,
                    role="ground_truth",
                    task=None,
                    seed=None,
                    observed_error=0.0,
                    **common,
                ),
            )

            route_records: list[dict[str, object]] = []
            for task in tasks:
                task_seed = (
                    int(args.eval_seed)
                    + current_split_index * len(ANY_STREAM_TASKS)
                    + ANY_STREAM_TASKS.index(task)
                )
                generator = torch.Generator(device=sampler.device).manual_seed(task_seed)
                result = sampler.generate_prepared(prepared, task.name, generator)
                prediction = (
                    result.prediction[0, :length]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                observed_error = _observed_stream_error(target, prediction, task)
                archive_path = package_dir / f"{task.name}.npz"
                np.savez_compressed(
                    archive_path,
                    **_qualitative_archive_values(
                        prediction,
                        role="conditional_prediction",
                        task=task,
                        seed=task_seed,
                        observed_error=observed_error,
                        **common,
                    ),
                )
                route_records.append(
                    {
                        "task": task.name,
                        "path": archive_path.name,
                        "observed_streams": list(task.observed_streams),
                        "generated_streams": list(task.generated_streams),
                        "seed": task_seed,
                        "observed_max_abs_error": observed_error,
                    }
                )

            package_manifest = {
                "format_version": "any_stream_qualitative_package_v1",
                "split_index": current_split_index,
                "sample_key": sample_key,
                "sequence_name": sequence_name,
                "collection": collection,
                "caption": captions[batch_index],
                "length": length,
                "ground_truth": gt_path.name,
                "routes": route_records,
                "frame_policy": (
                    "Choose one synchronized set of source frame indices and apply "
                    "it to ground truth and all three routes."
                ),
            }
            package_manifest_path = package_dir / "manifest.json"
            package_manifest_path.write_text(
                json.dumps(package_manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            packages.append(
                {
                    "split_index": current_split_index,
                    "directory": package_name,
                    "manifest": str(Path(package_name) / "manifest.json"),
                    "sample_key": sample_key,
                    "sequence_name": sequence_name,
                    "collection": collection,
                    "caption": captions[batch_index],
                    "length": length,
                }
            )
            print(
                f"exported_any_stream_package={len(packages)} "
                f"split_index={current_split_index} sequence={sequence_name} "
                f"frames={length} path={package_dir}",
                flush=True,
            )

        if len(packages) >= int(args.export_count):
            break

    if requested_names:
        found_names = {str(record["sequence_name"]) for record in packages}
        missing_names = sorted(requested_names.difference(found_names))
        if missing_names:
            raise ValueError(
                "Requested qualitative sequences were not found before export limit: "
                + ", ".join(missing_names)
            )
    if not packages:
        raise ValueError("Any-Stream qualitative export selected no test samples")

    manifest_path = output_dir / "manifest.json"
    manifest = {
        "format_version": "any_stream_qualitative_collection_v1",
        "checkpoint": str(checkpoint_path),
        "dataset": args.dataset,
        "split": args.split,
        "generation_steps": int(args.generation_steps),
        "base_seed": int(args.eval_seed),
        "start_index": int(args.export_start_index),
        "requested_sequence_names": sorted(requested_names),
        "selection": (
            "deterministic split order after optional exact-name filtering; no "
            "best-of-k selection within a package"
        ),
        "count": len(packages),
        "packages": packages,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"any_stream_qualitative_archives={output_dir} count={len(packages)} "
        f"manifest={manifest_path}",
        flush=True,
    )


def _single_item_batch(
    batch: Mapping[str, object], index: int, batch_size: int
) -> dict[str, object]:
    if not 0 <= index < batch_size:
        raise IndexError(f"Batch index {index} is outside [0, {batch_size})")
    result: dict[str, object] = {}
    for name, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
            result[name] = value[index : index + 1]
        elif isinstance(value, list) and len(value) == batch_size:
            result[name] = [value[index]]
        elif isinstance(value, tuple) and len(value) == batch_size:
            result[name] = (value[index],)
        else:
            result[name] = value
    # The collated motion tensor is padded to the longest sequence in its
    # original batch.  After slicing one candidate, keeping that longer padded
    # axis makes the encoded observed endpoints longer than the candidate's
    # generated Euler state.  Trim to the true length before VAE encoding so all
    # three latent streams share the same temporal dimension.
    motion = result.get("motion")
    lengths = result.get("lengths")
    if isinstance(motion, torch.Tensor) and isinstance(lengths, torch.Tensor):
        if motion.ndim != 3 or lengths.shape != (1,):
            raise ValueError("Single-item Any-Stream export requires [1,T,D] motion")
        frame_length = int(lengths[0].item())
        if not 0 < frame_length <= motion.shape[1]:
            raise ValueError(
                f"Invalid single-item frame length {frame_length} for {motion.shape}"
            )
        result["motion"] = motion[:, :frame_length]
    return result


def _observed_stream_error(
    target: np.ndarray, prediction: np.ndarray, task: AnyStreamTask
) -> float:
    errors = [
        float(
            np.max(
                np.abs(
                    prediction[..., stream_feature_slice(name)]
                    - target[..., stream_feature_slice(name)]
                )
            )
        )
        for name in task.observed_streams
    ]
    return max(errors, default=0.0)


def _qualitative_archive_values(
    motion: np.ndarray,
    *,
    role: str,
    task: AnyStreamTask | None,
    seed: int | None,
    observed_error: float,
    collection: str,
    sequence_name: str,
    sample_key: str,
    object_name: str,
    caption: str,
    split_index: int,
    checkpoint: Path,
    fps: float,
    steps: int,
    object_points: np.ndarray,
    obj_bps: np.ndarray | None,
    canonical_vertices: np.ndarray,
    object_faces: np.ndarray,
) -> dict[str, object]:
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 2 or motion.shape[1] != LIGHT_LAYOUT.motion_dim:
        raise ValueError(
            f"Qualitative motion must be [T, {LIGHT_LAYOUT.motion_dim}], got {motion.shape}"
        )
    length = motion.shape[0]
    rotation_6d = motion[
        :, LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end
    ]
    translation = motion[
        :, LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
    ]
    rotations = (
        rotation_6d_to_matrix(torch.from_numpy(rotation_6d).float()).cpu().numpy()
    )
    transformed_vertices = (
        np.matmul(
            canonical_vertices[None],
            np.transpose(rotations, (0, 2, 1)),
        )
        + translation[:, None, :]
    ).astype(np.float32, copy=False)
    observed_streams = () if task is None else task.observed_streams
    generated_streams = () if task is None else task.generated_streams
    values: dict[str, object] = {
        "motion": motion,
        "length": np.asarray(length, dtype=np.int64),
        "human_joints": motion[:, :156].reshape(length, 52, 3),
        "sequence_name": np.asarray(sequence_name),
        "seq_name": np.asarray(sequence_name),
        "sample_key": np.asarray(sample_key),
        "collection": np.asarray(collection),
        "object_name": np.asarray(object_name),
        "caption": np.asarray(caption),
        "text": np.asarray(caption),
        "archive_role": np.asarray(role),
        "task": np.asarray("ground_truth" if task is None else task.name),
        "observed_streams": np.asarray(observed_streams, dtype="U16"),
        "generated_streams": np.asarray(generated_streams, dtype="U16"),
        "observed_max_abs_error": np.asarray(observed_error, dtype=np.float32),
        "split_index": np.asarray(split_index, dtype=np.int64),
        "obj_points": np.asarray(object_points, dtype=np.float32),
        "canonical_object_vertices": np.asarray(canonical_vertices, dtype=np.float32),
        "object_faces": np.asarray(object_faces, dtype=np.int32),
        "object_rotation_6d": rotation_6d,
        "object_translation": translation,
        "object_vertices": transformed_vertices,
        "frame_ids": np.arange(length, dtype=np.int32),
        "fps": np.asarray(fps, dtype=np.float32),
        "units": np.asarray("m"),
        "up_axis": np.asarray("Y"),
        "format_version": np.asarray("any_stream_joint_hoi_prediction_v1"),
        "checkpoint": np.asarray(str(checkpoint)),
        "seed": np.asarray(-1 if seed is None else seed, dtype=np.int64),
        "steps": np.asarray(0 if seed is None else steps, dtype=np.int64),
    }
    if obj_bps is not None:
        values["obj_bps"] = np.asarray(obj_bps, dtype=np.float32)
    return values


def _object_mesh(
    data_root: Path,
    collection: str,
    sequence_name: str,
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    if "_" not in sequence_name:
        raise ValueError(f"Cannot infer object name from sequence: {sequence_name}")
    object_name = sequence_name.rsplit("_", 1)[1]
    key = (collection, object_name)
    cached = cache.get(key)
    if cached is not None:
        return cached
    dataset_name = sequence_name.rsplit("_", 1)[0].split("_")[0]
    candidates = (
        data_root / collection / "objects" / object_name / f"{object_name}.obj",
        data_root / dataset_name / "objects" / object_name / f"{object_name}.obj",
    )
    mesh_path = next((path for path in candidates if path.is_file()), None)
    if mesh_path is None:
        raise FileNotFoundError(
            "LIGHT object mesh is missing. Checked: "
            + ", ".join(str(path) for path in candidates)
        )
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Object asset must load as one Trimesh: {mesh_path}")
    result = (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32),
    )
    cache[key] = result
    return result


def _required_tensor(batch: Mapping[str, object], name: str) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Generation batch requires tensor {name}")
    return value


def _required_string_list(batch: Mapping[str, object], name: str) -> list[str]:
    value = batch.get(name)
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise TypeError(f"Generation batch requires non-empty string list {name}")
    return [str(item) for item in value]


def _safe_filename(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    )


def _render_tasks(
    args: argparse.Namespace,
    task_names: tuple[str, ...],
    loader: Iterable[Mapping[str, object]],
    full_evaluator: FlowGenerationEvaluator,
    conditional_evaluator: AnyStreamConditionalEvaluator,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    from visualization.training_mesh_renderer import PeriodicMeshRenderer

    renderer = PeriodicMeshRenderer(
        args.data_root,
        args.render_smplh_model_path,
        str(device),
        args.render_fit_profile,
        args.render_opengl_backend,
        args.render_fps,
    )
    output_dir = Path(
        args.render_dir
        or checkpoint_path.parent / "any_stream_demos" / checkpoint_path.stem
    )
    for task_name in task_names:
        task_dir = output_dir / task_name
        if task_name == "text_to_hoi":
            full_evaluator.render_samples(
                loader,
                renderer,
                task_dir,
                args.render_count,
                args.render_max_frames,
                args.eval_seed + TASK_NAMES.index(task_name),
            )
        else:
            conditional_evaluator.render_samples(
                loader,
                task_name,
                renderer,
                task_dir,
                args.render_count,
                args.render_max_frames,
                args.eval_seed + TASK_NAMES.index(task_name),
            )
    print(f"any_stream_videos={output_dir}", flush=True)


def _summarize_runs(
    runs: list[dict[str, dict[str, float]]],
    task_names: tuple[str, ...],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    means: dict[str, dict[str, float]] = {}
    confidence95: dict[str, dict[str, float]] = {}
    for task_name in task_names:
        metric_names = tuple(runs[0][task_name])
        means[task_name] = {
            name: float(np.mean([run[task_name][name] for run in runs]))
            for name in metric_names
        }
        confidence95[task_name] = {
            name: float(
                np.std([run[task_name][name] for run in runs])
                * 1.96
                / math.sqrt(len(runs))
            )
            for name in metric_names
        }
    return means, confidence95


def _checkpoint_bps_dim(condition_state: Mapping[str, object]) -> int:
    weight = condition_state.get("bps_projection.0.weight")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
        raise KeyError("Any-Stream checkpoint lacks BPS LayerNorm weights")
    return int(weight.shape[0])


def _print_full(
    repeat: int,
    repeats: int,
    seed: int,
    metrics: Mapping[str, float],
) -> None:
    print(
        f"task=text_to_hoi repeat={repeat + 1}/{repeats} seed={seed} "
        f"FID={metrics['light_fid']:.4f} R@1/2/3="
        f"{metrics['light_r_precision_top1']:.4f}/"
        f"{metrics['light_r_precision_top2']:.4f}/"
        f"{metrics['light_r_precision_top3']:.4f} "
        f"C-F1={metrics['light_contact_f1']:.4f}",
        flush=True,
    )


def _print_conditional(
    repeat: int,
    repeats: int,
    seed: int,
    task_name: str,
    metrics: Mapping[str, float],
) -> None:
    summary = [
        f"task={task_name}",
        f"repeat={repeat + 1}/{repeats}",
        f"seed={seed}",
        f"observed={metrics['observed_max_abs_error']:.1e}",
    ]
    for name, label in (
        ("body_root_relative_mpjpe_mm", "Body-MPJPE-mm"),
        ("root_translation_error_mm", "Root-mm"),
        ("hand_jpe_mm", "HandJPE-mm"),
        ("object_center_error_m", "Ec-m"),
        ("object_v2v_error_m", "Ev2v-m"),
    ):
        if name in metrics:
            summary.append(f"{label}={metrics[name]:.4f}")
    for name, label in (
        ("contact_precision", "C-P"),
        ("contact_recall", "C-R"),
        ("contact_accuracy", "C-Acc"),
        ("contact_f1", "C-F1"),
        ("contact_percent", "c%"),
    ):
        if name in metrics:
            summary.append(f"{label}={metrics[name]:.4f}")
    print(" ".join(summary), flush=True)


def _configure_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


if __name__ == "__main__":
    main()
