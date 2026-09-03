# Project entry point for direct tri-stream HOI latent flow.
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

from data import build_hoi_loader
from evaluation.checkpoint import load_checkpoint_config, load_vae_checkpoint
from evaluation.flow_generation import DirectCouplingGenerationSampler
from model.hoi_flow import (
    HOIConditionEncoder,
    STREAMS,
    AnyStreamTaskSampler,
    TriStreamCouplingDiT,
    initialize_any_stream_from_text_to_hoi,
)
from train.coupling_flow_trainer import (
    DirectCouplingFlowTrainer,
    compact_best_checkpoints,
)
from train.endpoint_geometry import EndpointGeometryConfig, EndpointGeometryLoss
from train.generation_setup import build_generation_validation
from train.online_latents import (
    StreamLatentNormalizer,
    load_or_compute_latent_statistics,
)


def parse_args(
    default_config: str = "configs/coupling_flow.json",
) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=default_config)
    config_args, _ = config_parser.parse_known_args()
    config_path = Path(config_args.config)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing direct coupling-flow configuration: {config_path}"
        )
    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.set_defaults(**json.loads(config_path.read_text()))
    parser.add_argument("--dataset", choices=("omomo", "behave", "interact"))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--vae-checkpoint")
    parser.add_argument("--latent-statistics")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--text-model-path")
    parser.add_argument("--light-fid-checkpoint")
    parser.add_argument("--light-text-model-path")
    parser.add_argument("--light-r-precision-batch-size", type=int)
    parser.add_argument("--generation-batch-size", type=int)
    parser.add_argument("--generation-max-frames", type=int)
    parser.add_argument("--generation-steps", type=int)
    parser.add_argument("--validation-every-epochs", type=int)
    parser.add_argument("--checkpoint-every-epochs", type=int)
    parser.add_argument("--generation-every-epochs", type=int)
    parser.add_argument("--r-precision-selection", choices=("top1", "top2", "top3"))
    parser.add_argument("--render-every-epochs", type=int)
    parser.add_argument("--render-samples", type=int)
    parser.add_argument("--render-max-frames", type=int)
    parser.add_argument("--render-smplh-model-path")
    parser.add_argument("--render-fit-profile", choices=("fast", "light"))
    parser.add_argument("--render-opengl-backend")
    parser.add_argument("--render-fps", type=int)
    parser.add_argument("--generation-seed", type=int)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--num-experts", type=int)
    parser.add_argument("--top-experts", type=int)
    parser.add_argument("--mlp-ratio", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--completion-adapter-dim", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lr-warmup-fraction", type=float)
    parser.add_argument("--lr-min-ratio", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--condition-drop-probability", type=float)
    parser.add_argument("--routing-balance-weight", type=float)
    parser.add_argument("--any-stream-enabled", action=argparse.BooleanOptionalAction)
    parser.add_argument("--text-to-hoi-weight", type=float)
    parser.add_argument("--completion-weight", type=float)
    parser.add_argument("--initialize-checkpoint")
    parser.add_argument("--backbone-learning-rate-ratio", type=float)
    parser.add_argument("--warm-start-freeze-fraction", type=float)
    parser.add_argument("--geometry-enabled", action=argparse.BooleanOptionalAction)
    parser.add_argument("--geometry-batch-size", type=int)
    parser.add_argument("--geometry-window-frames", type=int)
    parser.add_argument("--geometry-flow-time-min", type=float)
    parser.add_argument("--geometry-flow-time-max", type=float)
    parser.add_argument("--geometry-contact-threshold-m", type=float)
    parser.add_argument("--geometry-contact-softness-m", type=float)
    parser.add_argument("--geometry-contact-bce-weight", type=float)
    parser.add_argument("--geometry-contact-dice-weight", type=float)
    parser.add_argument("--geometry-contact-positive-weight", type=float)
    parser.add_argument("--geometry-anchor-weight", type=float)
    parser.add_argument("--geometry-episode-weight", type=float)
    parser.add_argument("--geometry-anchor-scale-m", type=float)
    parser.add_argument("--geometry-episode-scale-m", type=float)
    parser.add_argument("--geometry-episode-strides", type=int, nargs="+")
    parser.add_argument("--geometry-body-to-object-weight", type=float)
    parser.add_argument("--geometry-object-to-body-weight", type=float)
    parser.add_argument("--geometry-contact-warmup-fraction", type=float)
    parser.add_argument("--geometry-penetration-start-fraction", type=float)
    parser.add_argument("--geometry-penetration-ramp-fraction", type=float)
    parser.add_argument("--geometry-penetration-tolerance-m", type=float)
    parser.add_argument("--geometry-object-topk-fraction", type=float)
    parser.add_argument("--geometry-require-sdf", action=argparse.BooleanOptionalAction)
    parser.add_argument("--geometry-body-radius-m", type=float)
    parser.add_argument("--geometry-torso-radius-m", type=float)
    parser.add_argument("--geometry-hand-radius-m", type=float)
    parser.add_argument("--geometry-body-completion-weight", type=float)
    parser.add_argument("--geometry-hand-completion-weight", type=float)
    parser.add_argument("--geometry-object-completion-weight", type=float)
    parser.add_argument("--geometry-body-completion-scale-m", type=float)
    parser.add_argument("--geometry-hand-completion-scale-m", type=float)
    parser.add_argument("--geometry-object-completion-scale-m", type=float)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction)
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"))
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--compact-existing-best-checkpoints", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_cuda_performance(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def main(
    default_config: str = "configs/coupling_flow.json",
    require_any_stream: bool = False,
) -> None:
    args = parse_args(default_config)
    if require_any_stream and not bool(args.any_stream_enabled):
        raise ValueError(
            "The Any-Stream training entry point cannot disable Any-Stream paths"
        )
    if args.compact_existing_best_checkpoints:
        compacted, removed_invalid = compact_best_checkpoints(args.output_dir)
        for checkpoint_path in compacted:
            print(f"compacted={checkpoint_path}", flush=True)
        for checkpoint_path in removed_invalid:
            print(f"removed_invalid={checkpoint_path}", flush=True)
        return
    seed_everything(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    configure_cuda_performance(device)
    vae_config = load_checkpoint_config(args.vae_checkpoint)
    if str(vae_config["dataset"]) != args.dataset:
        raise ValueError(
            f"VAE checkpoint dataset={vae_config['dataset']} does not match direct-flow dataset={args.dataset}"
        )
    if not bool(vae_config.get("normalize", False)):
        raise ValueError(
            "Direct flow currently requires a VAE trained with normalized 195-D motion"
        )
    vae = load_vae_checkpoint(args.vae_checkpoint, vae_config, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    statistics_path = (
        Path(args.latent_statistics)
        if args.latent_statistics
        else output_dir / "latent_statistics.pt"
    )
    args.latent_statistics = str(statistics_path)
    statistics_loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split="train",
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        normalize=True,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        random_crop=False,
        random_caption=False,
        load_obj_bps=False,
    )
    statistics = load_or_compute_latent_statistics(
        statistics_path, vae, statistics_loader, device, args.vae_checkpoint
    )
    del statistics_loader
    latent_dims = {name: int(statistics[name]["mean"].numel()) for name in STREAMS}
    if latent_dims != vae.latent_dims:
        raise ValueError(
            f"Latent statistics dimensions {latent_dims} do not match VAE dimensions {vae.latent_dims}"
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
        load_obj_bps=True,
        continuous=True,
    )
    validation_loader = build_hoi_loader(
        data_root=args.data_root,
        dataset=args.dataset,
        split="test",
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        normalize=True,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        seed=args.seed,
        random_crop=False,
        random_caption=False,
        load_obj_bps=True,
    )
    dataset = train_loader.dataset
    sample = dataset[0]
    obj_bps = sample.get("obj_bps") if isinstance(sample, dict) else None
    if not isinstance(obj_bps, torch.Tensor):
        raise ValueError(
            "Direct coupling flow requires obj_bps in every training archive"
        )
    data_bps_dim = int(obj_bps.numel())
    if args.bps_dim != data_bps_dim:
        print(f"bps_dim=config:{args.bps_dim}->data:{data_bps_dim}", flush=True)
        args.bps_dim = data_bps_dim
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True) + "\n"
    )
    condition_encoder = HOIConditionEncoder(
        args.text_model_path,
        hidden_size=args.hidden_size,
        bps_dim=args.bps_dim,
        max_text_tokens=args.max_text_tokens,
        freeze_text=args.freeze_text,
    )
    model = TriStreamCouplingDiT(
        latent_dims,
        hidden_size=args.hidden_size,
        heads=args.heads,
        layers=args.layers,
        num_experts=args.num_experts,
        top_experts=args.top_experts,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        any_stream_conditioning=bool(args.any_stream_enabled),
        completion_adapter_dim=args.completion_adapter_dim,
    )
    initialization_checkpoint = None
    if args.any_stream_enabled and not args.resume_checkpoint:
        if not args.initialize_checkpoint:
            raise ValueError(
                "Any-Stream training requires initialize_checkpoint from the "
                "validated Text2HOI generator"
            )
        initialization_path = Path(args.initialize_checkpoint)
        if not initialization_path.is_file():
            raise FileNotFoundError(
                f"Text2HOI initialization checkpoint not found: {initialization_path}"
            )
        initialization = torch.load(
            initialization_path,
            map_location="cpu",
            weights_only=False,
        )
        if initialization.get("training_mode") != "direct_joint_flow":
            raise ValueError(
                "Any-Stream initialization must be a direct_joint_flow Text2HOI "
                f"checkpoint: {initialization_path}"
            )
        inherited = initialization.get("model")
        inherited_condition = initialization.get("condition_encoder")
        if not isinstance(inherited, dict) or not isinstance(
            inherited_condition, dict
        ):
            raise ValueError(
                f"Text2HOI checkpoint is incomplete: {initialization_path}"
            )
        new_parameters = initialize_any_stream_from_text_to_hoi(model, inherited)
        condition_encoder.load_state_dict(inherited_condition, strict=True)
        initialization_checkpoint = str(initialization_path)
        print(
            f"upcycled_text_to_hoi={initialization_path} "
            f"new_any_stream_tensors={len(new_parameters)}",
            flush=True,
        )
        del initialization
    normalizer = StreamLatentNormalizer(statistics, device)
    endpoint_geometry = None
    if args.geometry_enabled:
        geometry_config = EndpointGeometryConfig(
            batch_size=args.geometry_batch_size,
            window_frames=args.geometry_window_frames,
            flow_time_min=args.geometry_flow_time_min,
            flow_time_max=args.geometry_flow_time_max,
            contact_threshold_m=args.geometry_contact_threshold_m,
            contact_softness_m=args.geometry_contact_softness_m,
            contact_bce_weight=args.geometry_contact_bce_weight,
            contact_dice_weight=args.geometry_contact_dice_weight,
            contact_positive_weight=args.geometry_contact_positive_weight,
            anchor_weight=args.geometry_anchor_weight,
            episode_weight=args.geometry_episode_weight,
            anchor_scale_m=args.geometry_anchor_scale_m,
            episode_scale_m=args.geometry_episode_scale_m,
            episode_strides=tuple(args.geometry_episode_strides),
            body_to_object_weight=args.geometry_body_to_object_weight,
            object_to_body_weight=args.geometry_object_to_body_weight,
            contact_warmup_fraction=args.geometry_contact_warmup_fraction,
            penetration_start_fraction=args.geometry_penetration_start_fraction,
            penetration_ramp_fraction=args.geometry_penetration_ramp_fraction,
            penetration_tolerance_m=args.geometry_penetration_tolerance_m,
            object_topk_fraction=args.geometry_object_topk_fraction,
            require_sdf=args.geometry_require_sdf,
            body_radius_m=args.geometry_body_radius_m,
            torso_radius_m=args.geometry_torso_radius_m,
            hand_radius_m=args.geometry_hand_radius_m,
            body_completion_weight=args.geometry_body_completion_weight,
            hand_completion_weight=args.geometry_hand_completion_weight,
            object_completion_weight=args.geometry_object_completion_weight,
            body_completion_scale_m=args.geometry_body_completion_scale_m,
            hand_completion_scale_m=args.geometry_hand_completion_scale_m,
            object_completion_scale_m=args.geometry_object_completion_scale_m,
        )
        endpoint_geometry = EndpointGeometryLoss(
            geometry_config, vae, normalizer, args.data_root, device
        )
    sampler = DirectCouplingGenerationSampler(
        model, condition_encoder, device, args.generation_steps
    )
    (
        generation_evaluator,
        generation_loader,
        video_renderer,
    ) = build_generation_validation(args, normalizer, sampler, vae, device)
    task_sampler = None
    training_mode = "direct_joint_flow"
    if args.any_stream_enabled:
        task_sampler = AnyStreamTaskSampler(
            text_to_hoi_weight=args.text_to_hoi_weight,
            completion_weight=args.completion_weight,
        )
        training_mode = "any_stream_joint_flow"
    trainer = DirectCouplingFlowTrainer(
        model,
        condition_encoder,
        vae,
        normalizer,
        output_dir,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        device=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        condition_drop_probability=args.condition_drop_probability,
        routing_balance_weight=args.routing_balance_weight,
        lr_warmup_fraction=args.lr_warmup_fraction,
        lr_min_ratio=args.lr_min_ratio,
        endpoint_geometry=endpoint_geometry,
        generation_evaluator=generation_evaluator,
        generation_loader=generation_loader,
        validation_every_epochs=args.validation_every_epochs,
        checkpoint_every_epochs=args.checkpoint_every_epochs,
        generation_every_epochs=args.generation_every_epochs,
        r_precision_selection=args.r_precision_selection,
        render_every_epochs=args.render_every_epochs,
        render_samples=args.render_samples,
        render_max_frames=args.render_max_frames,
        video_renderer=video_renderer,
        generation_seed=args.generation_seed,
        task_sampler=task_sampler,
        training_mode=training_mode,
        backbone_learning_rate_ratio=args.backbone_learning_rate_ratio,
        warm_start_freeze_fraction=args.warm_start_freeze_fraction,
        initialization_checkpoint=initialization_checkpoint,
    )
    if args.resume_checkpoint:
        trainer.load_checkpoint(args.resume_checkpoint)
    flow_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"coupling_flow={trainer.training_mode}:TSC-DiT+MoCE params={flow_parameters / 1_000_000:.1f}M "
        f"batch={args.batch_size} amp={args.amp_dtype} workers={args.num_workers} "
        f"endpoint_geometry={'on' if endpoint_geometry is not None else 'off'} "
        f"task_weights={None if task_sampler is None else task_sampler.probabilities.tolist()} "
        f"statistics={statistics_path}",
        flush=True,
    )
    trainer.fit(train_loader, validation_loader, epochs=args.epochs)


if __name__ == "__main__":
    main()
