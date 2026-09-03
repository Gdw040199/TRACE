# Frozen runtime factored from evaluation/evaluate_coupling_flow.py and the Gradio generator.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from evaluation.flow_generation import DirectCouplingGenerationSampler
from model.hoi_flow import (
    HOIConditionEncoder,
    STREAMS,
    TriStreamCouplingDiT,
    load_text_to_hoi_state_dict,
)
from model.latent_hoi.temporal import latent_lengths
from train.online_latents import StreamLatentNormalizer
from train.unified_hoi_setup import load_flow_statistics, load_frozen_vae


@dataclass
class FrozenDirectFlowGenerator:
    vae: torch.nn.Module
    flow: TriStreamCouplingDiT
    condition_encoder: HOIConditionEncoder
    normalizer: StreamLatentNormalizer
    sampler: DirectCouplingGenerationSampler
    device: torch.device
    checkpoint_path: Path
    statistics_path: Path

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        vae_checkpoint: str | Path,
        statistics_path: str | Path | None,
        text_model_path: str | Path,
        flow_config: Mapping[str, object],
        device: torch.device,
        steps: int,
    ) -> "FrozenDirectFlowGenerator":
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Direct-flow checkpoint is missing: {checkpoint_path}"
            )
        statistics, resolved_statistics = load_flow_statistics(
            checkpoint_path, statistics_path
        )
        vae = load_frozen_vae(vae_checkpoint, device)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        training_mode = payload.get("training_mode")
        if training_mode not in {"direct_joint_flow", "any_stream_joint_flow"}:
            raise ValueError(
                f"Not a supported coupling-flow checkpoint: {checkpoint_path}"
            )
        if training_mode == "any_stream_joint_flow" and int(
            payload.get("any_stream_schema_version", -1)
        ) != 2:
            raise ValueError(
                "The selected Any-Stream checkpoint uses the retired seven-path "
                "schema and cannot be loaded by the mask-routed runtime"
            )
        latent_dims = {
            name: int(torch.as_tensor(statistics[name]["mean"]).numel())
            for name in STREAMS
        }
        flow = TriStreamCouplingDiT(
            latent_dims=latent_dims,
            hidden_size=int(flow_config["hidden_size"]),
            heads=int(flow_config["heads"]),
            layers=int(flow_config["layers"]),
            num_experts=int(flow_config["num_experts"]),
            top_experts=int(flow_config["top_experts"]),
            mlp_ratio=float(flow_config["mlp_ratio"]),
            dropout=float(flow_config["dropout"]),
            any_stream_conditioning=training_mode == "any_stream_joint_flow",
            completion_adapter_dim=int(flow_config.get("completion_adapter_dim", 64)),
        ).to(device)
        model_state = payload.get("model")
        condition_state = payload.get("condition_encoder")
        if not isinstance(model_state, Mapping) or not isinstance(
            condition_state, Mapping
        ):
            raise ValueError(
                "Direct-flow checkpoint lacks model or condition encoder state"
            )
        bps_weight = condition_state.get("bps_projection.0.weight")
        if not isinstance(bps_weight, torch.Tensor) or bps_weight.ndim != 1:
            raise KeyError("Direct-flow checkpoint lacks BPS LayerNorm weights")
        bps_dim = int(bps_weight.shape[0])
        configured_bps_dim = flow_config.get("bps_dim")
        if configured_bps_dim is not None and int(configured_bps_dim) != bps_dim:
            raise ValueError(
                f"Configured bps_dim={configured_bps_dim}, checkpoint requires {bps_dim}"
            )
        condition = HOIConditionEncoder(
            text_model_path,
            hidden_size=int(flow_config["hidden_size"]),
            bps_dim=bps_dim,
            max_text_tokens=int(flow_config.get("max_text_tokens", 64)),
            freeze_text=bool(flow_config.get("freeze_text", True)),
        ).to(device)
        if training_mode == "direct_joint_flow":
            load_text_to_hoi_state_dict(flow, model_state)
        else:
            flow.load_state_dict(model_state, strict=True)
        condition.load_state_dict(condition_state, strict=True)
        del payload
        for module in (vae, flow, condition):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            module.eval()
        normalizer = StreamLatentNormalizer(statistics, device)
        sampler = DirectCouplingGenerationSampler(flow, condition, device, steps)
        return cls(
            vae=vae,
            flow=flow,
            condition_encoder=condition,
            normalizer=normalizer,
            sampler=sampler,
            device=device,
            checkpoint_path=checkpoint_path,
            statistics_path=resolved_statistics,
        )

    @torch.inference_mode()
    def generate(
        self,
        captions: Sequence[str],
        obj_bps: torch.Tensor,
        frame_lengths: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if len(captions) != obj_bps.shape[0] or len(captions) != frame_lengths.shape[0]:
            raise ValueError("Caption, BPS, and frame-length batch sizes must match")
        frame_lengths = frame_lengths.to(self.device, non_blocking=True).long()
        sample_batch = {
            "captions": list(captions),
            "obj_bps": obj_bps.to(self.device, non_blocking=True),
            "latent_lengths": latent_lengths(
                frame_lengths, int(self.vae.downsample_levels)
            ),
        }
        normalized_latents = self.sampler.sample(sample_batch, generator)
        latents = self.normalizer.denormalize(normalized_latents)
        maximum_frames = int(frame_lengths.max().item())
        normalized_motion = self.vae.decode(latents, maximum_frames)
        return normalized_motion.float() * self.vae.motion_std.view(
            1, 1, -1
        ) + self.vae.motion_mean.view(1, 1, -1)

    def make_generator(self, seed: int) -> torch.Generator:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        return generator
