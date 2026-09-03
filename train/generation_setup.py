# Project setup for periodic LIGHT generation evaluation and prediction-only mesh videos.
from __future__ import annotations

from argparse import Namespace

import torch

from data import build_hoi_loader
from evaluation.flow_generation import (
    DirectCouplingGenerationSampler,
    FlowGenerationEvaluator,
    LatentSampler,
)
from evaluation.light_fid import LIGHTReconstructionFID
from model.latent_hoi import SplitTemporalVAE


def build_generation_validation(
    args: Namespace,
    normalizer: object,
    sampler: LatentSampler,
    vae: SplitTemporalVAE,
    device: torch.device,
) -> tuple[object | None, object | None, object | None]:
    enabled = int(args.generation_every_epochs) > 0 or int(args.render_every_epochs) > 0
    if not enabled:
        return None, None, None
    evaluator_checkpoint = getattr(args, "light_fid_checkpoint", None)
    if not evaluator_checkpoint:
        raise ValueError("Periodic flow validation requires light_fid_checkpoint")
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
        evaluator_checkpoint, args.data_root, device, args.light_text_model_path
    )
    evaluator = FlowGenerationEvaluator(
        light_evaluator,
        vae,
        normalizer,
        sampler,
        device,
        r_precision_batch_size=args.light_r_precision_batch_size,
        protocol_frames=args.generation_max_frames,
    )
    if bool(getattr(args, "any_stream_enabled", False)):
        from evaluation.any_stream import (
            AnyStreamConditionalEvaluator,
            AnyStreamGenerationSampler,
            AnyStreamPeriodicEvaluator,
        )

        if not isinstance(sampler, DirectCouplingGenerationSampler):
            raise TypeError(
                "Any-Stream validation requires the direct coupling sampler"
            )
        conditional_sampler = AnyStreamGenerationSampler(
            sampler.model,
            sampler.condition_encoder,
            vae,
            normalizer,
            device,
            args.generation_steps,
        )
        evaluator = AnyStreamPeriodicEvaluator(
            evaluator,
            AnyStreamConditionalEvaluator(
                conditional_sampler,
                device,
                penetration=evaluator.penetration,
                protocol_frames=args.generation_max_frames,
            ),
        )
    renderer = None
    if int(args.render_every_epochs) > 0:
        from visualization.training_mesh_renderer import PeriodicMeshRenderer

        renderer = PeriodicMeshRenderer(
            args.data_root,
            args.render_smplh_model_path,
            args.device,
            args.render_fit_profile,
            args.render_opengl_backend,
            args.render_fps,
        )
    return evaluator, loader, renderer
