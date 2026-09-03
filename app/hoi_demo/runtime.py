# Runtime adapted from evaluation/evaluate_coupling_flow.py and evaluation/evaluate_unified_hoi.py.
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
import re
import threading
import uuid

import numpy as np
import torch

from evaluation.checkpoint import resolve_device
from evaluation.any_stream import AnyStreamGenerationSampler
from evaluation.flow_generation import DirectCouplingGenerationSampler
from model.hoi_flow import (
    ANY_STREAM_TASK_BY_NAME,
    HOIConditionEncoder,
    STREAMS,
    TriStreamCouplingDiT,
)
from model.hoi_language.tasks import format_hoi_question
from model.hoi_language.unified import UnifiedHOILanguageModel
from model.latent_hoi.temporal import latent_lengths
from train.online_latents import encode_posterior_means
from train.unified_hoi_setup import (
    build_normalizer,
    load_flow_statistics,
    load_frozen_direct_flow,
    load_frozen_vae,
)
from visualization.training_mesh_renderer import PeriodicMeshRenderer

from .config import DemoSettings
from .samples import DemoSample, SampleCatalog, export_project_archive


CAPTION_PROMPT = "Describe the human-object interaction."


class UnifiedHOIDemoRuntime:
    def __init__(self, settings: DemoSettings) -> None:
        self.settings = settings
        self.device = resolve_device(settings.device)
        _configure_cuda(self.device)
        self.catalog = SampleCatalog(
            settings.data_root,
            settings.dataset,
            settings.split,
            settings.max_frames,
        )
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._vae = None
        self._generation_flow = None
        self._generation_normalizer = None
        self._generation_condition_encoder = None
        self._generation_sampler = None
        self._completion_sampler = None
        self._caption_flow = None
        self._caption_normalizer = None
        self._language = None
        self._language_state: Mapping[str, object] | None = None
        self._language_adapter_loaded = False
        self._unified = None
        self._renderer = None
        self._input_videos: OrderedDict[str, Path] = OrderedDict()

    def generate(
        self,
        caption: str,
        object_index: str,
        frames: int,
        seed: int,
        steps: int,
    ) -> tuple[str, str, str]:
        caption = caption.strip()
        if not caption:
            raise ValueError("Text prompt cannot be empty")
        reference = self.catalog.load(object_index)
        if reference.obj_bps is None:
            raise ValueError(
                "The selected object does not contain obj_bps conditioning"
            )
        frames = max(1, min(int(frames), self.settings.max_frames))
        steps = max(1, int(steps))
        with self._lock:
            self._ensure_generator()
            frame_lengths = torch.tensor([frames], device=self.device, dtype=torch.long)
            batch = {
                "latent_lengths": latent_lengths(
                    frame_lengths, self._vae.downsample_levels
                ),
                "captions": [caption],
                "obj_bps": torch.from_numpy(reference.obj_bps)
                .unsqueeze(0)
                .to(self.device),
            }
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed))
            previous_steps = self._generation_sampler.steps
            self._generation_sampler.steps = steps
            try:
                normalized_latents = self._generation_sampler.sample(batch, generator)
            finally:
                self._generation_sampler.steps = previous_steps
            latents = self._generation_normalizer.denormalize(normalized_latents)
            normalized_motion = self._vae.decode(latents, frames)
            motion = (
                (
                    normalized_motion.float() * self._vae.motion_std.view(1, 1, -1)
                    + self._vae.motion_mean.view(1, 1, -1)
                )[0]
                .detach()
                .cpu()
                .numpy()
            )
            generated = DemoSample(
                motion=np.ascontiguousarray(motion),
                normalized_motion=np.ascontiguousarray(
                    normalized_motion[0].float().cpu().numpy()
                ),
                length=frames,
                sequence_name=reference.sequence_name,
                collection=reference.collection,
                object_points=reference.object_points,
                obj_bps=reference.obj_bps,
                caption=caption,
                source="generated",
            )
            stem = self._artifact_stem("generation", reference.object_category)
            video_path = self.settings.output_dir / f"{stem}.mp4"
            archive_path = self.settings.output_dir / f"{stem}.npz"
            with torch.enable_grad():
                self._ensure_renderer().render_prediction(
                    generated.motion,
                    generated.collection,
                    generated.sequence_name,
                    video_path,
                    caption,
                )
            export_project_archive(generated, archive_path, caption)
        metadata = _metadata(generated, f"seed {int(seed)} | {steps} steps")
        return str(video_path), str(archive_path), metadata

    def complete(
        self,
        source: str,
        sample_index: str,
        upload_path: str | None,
        task_name: str,
        seed: int,
        steps: int,
    ) -> tuple[str, str, str]:
        sample = self._load_sample(source, sample_index, upload_path)
        if sample.obj_bps is None:
            raise ValueError("Stream completion requires obj_bps conditioning")
        if not sample.caption:
            raise ValueError("Stream completion requires an annotated text condition")
        try:
            task = ANY_STREAM_TASK_BY_NAME[task_name]
        except KeyError as error:
            raise ValueError(f"Unsupported stream-completion route: {task_name}") from error
        if not task.observed_streams:
            raise ValueError("The completion tab requires exactly one missing stream")
        steps = max(1, int(steps))
        with self._lock:
            self._ensure_generator()
            batch = {
                "motion": torch.from_numpy(sample.motion).unsqueeze(0),
                "lengths": torch.tensor([sample.length], dtype=torch.long),
                "captions": [sample.caption],
                "obj_bps": torch.from_numpy(sample.obj_bps).unsqueeze(0),
            }
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            previous_steps = self._completion_sampler.steps
            self._completion_sampler.steps = steps
            try:
                result = self._completion_sampler.generate(batch, task.name, generator)
            finally:
                self._completion_sampler.steps = previous_steps
            motion = (
                result.prediction[0, : sample.length]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            normalized_motion = (
                motion - self._vae.motion_mean.detach().cpu().numpy()[None]
            ) / self._vae.motion_std.detach().cpu().numpy()[None]
            completed = DemoSample(
                motion=np.ascontiguousarray(motion),
                normalized_motion=np.ascontiguousarray(normalized_motion),
                length=sample.length,
                sequence_name=sample.sequence_name,
                collection=sample.collection,
                object_points=sample.object_points,
                obj_bps=sample.obj_bps,
                caption=sample.caption,
                source="completed",
            )
            stem = self._artifact_stem("completion", task.generated_streams[0])
            video_path = self.settings.output_dir / f"{stem}.mp4"
            archive_path = self.settings.output_dir / f"{stem}.npz"
            with torch.enable_grad():
                self._ensure_renderer().render_completion(
                    completed.motion,
                    completed.collection,
                    completed.sequence_name,
                    video_path,
                    completed.caption,
                    task.name,
                )
            export_project_archive(completed, archive_path, completed.caption)
        route = f"{'+'.join(task.observed_streams)} → {task.generated_streams[0]}"
        metadata = _metadata(
            completed,
            f"{route} | seed {int(seed)} | {steps} steps",
        )
        return str(video_path), str(archive_path), metadata

    def prepare_understanding(
        self,
        source: str,
        sample_index: str,
        upload_path: str | None,
    ) -> tuple[str, str, str]:
        sample = self._load_sample(source, sample_index, upload_path)
        with self._lock:
            video_cache_key = (
                f"{sample.collection}:{sample.sequence_name}:{sample.length}"
            )
            video_path = (
                self._input_videos.get(video_cache_key)
                if sample.source == "dataset"
                else None
            )
            if video_path is None or not video_path.is_file():
                video_path = (
                    self.settings.output_dir
                    / f"{self._artifact_stem('input', sample.object_category)}.mp4"
                )
                with torch.enable_grad():
                    self._ensure_renderer().render_input(
                        sample.motion,
                        sample.collection,
                        sample.sequence_name,
                        video_path,
                    )
                if sample.source == "dataset":
                    self._input_videos[video_cache_key] = video_path
                    self._trim_cache(self._input_videos)
            caption = self._caption(sample)
        return (
            str(video_path),
            _metadata(
                sample, "uploaded" if sample.source == "upload" else "test sample"
            ),
            caption,
        )

    def _load_sample(
        self,
        source: str,
        sample_index: str,
        upload_path: str | None,
    ) -> DemoSample:
        if source == "Upload .npz":
            if not upload_path:
                raise ValueError("Select a project-format .npz archive")
            return self.catalog.load_upload(upload_path, self.settings.upload_max_mib)
        return self.catalog.load(sample_index)

    def chat(self, message: str, history: Sequence[object] | None = None) -> str:
        message = message.strip()
        if not message:
            raise ValueError("Message cannot be empty")
        prompt = _conversation_prompt(message, history or ())
        with self._lock:
            language = self._ensure_language(load_adapter=False)
            return language.generate_base_answers(
                [prompt],
                generation_tokens=self.settings.generation_tokens,
                generation_steps=self.settings.language_generation_steps,
                temperature=self.settings.generation_temperature,
                cfg_scale=self.settings.generation_cfg_scale,
            )[0]

    def _ensure_vae(self) -> None:
        if self._vae is None:
            self._vae = load_frozen_vae(self.settings.vae_checkpoint, self.device)

    def _ensure_caption_backbone(self) -> None:
        if self._caption_flow is not None:
            return
        self._ensure_vae()
        statistics, _ = load_flow_statistics(
            self.settings.flow_checkpoint,
            self.settings.latent_statistics,
        )
        self._caption_flow = load_frozen_direct_flow(
            self.settings.flow_checkpoint,
            self.settings.flow_config(),
            statistics,
            self.device,
        )
        self._caption_normalizer = build_normalizer(statistics, self.device)

    def _ensure_generator(self) -> None:
        if self._generation_sampler is not None:
            return
        self._ensure_vae()
        statistics, _ = load_flow_statistics(
            self.settings.generation_checkpoint,
            self.settings.generation_latent_statistics,
        )
        latent_dims = {
            name: int(torch.as_tensor(statistics[name]["mean"]).numel())
            for name in STREAMS
        }
        flow_config = self.settings.generation_flow_config()
        payload = torch.load(
            self.settings.generation_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        if payload.get("training_mode") != "any_stream_joint_flow":
            raise ValueError(
                "The InterAct demo generator must be an any_stream_joint_flow "
                f"checkpoint: {self.settings.generation_checkpoint}"
            )
        if int(payload.get("any_stream_schema_version", -1)) != 2:
            raise ValueError("The InterAct demo requires Any-Stream schema version 2")
        model_state = payload.get("model")
        condition_state = payload.get("condition_encoder")
        if not isinstance(model_state, Mapping) or not isinstance(
            condition_state, Mapping
        ):
            raise ValueError("Any-Stream checkpoint lacks model or condition state")
        flow = TriStreamCouplingDiT(
            latent_dims=latent_dims,
            hidden_size=int(flow_config["hidden_size"]),
            heads=int(flow_config["heads"]),
            layers=int(flow_config["layers"]),
            num_experts=int(flow_config["num_experts"]),
            top_experts=int(flow_config["top_experts"]),
            mlp_ratio=float(flow_config["mlp_ratio"]),
            dropout=float(flow_config["dropout"]),
            any_stream_conditioning=True,
            completion_adapter_dim=int(flow_config["completion_adapter_dim"]),
        ).to(self.device)
        flow.load_state_dict(model_state, strict=True)
        bps_weight = condition_state.get("bps_projection.0.weight")
        if bps_weight is None:
            raise KeyError("Any-Stream checkpoint lacks BPS LayerNorm weights")
        condition = HOIConditionEncoder(
            self.settings.text_model_path,
            hidden_size=int(flow_config["hidden_size"]),
            bps_dim=int(torch.as_tensor(bps_weight).numel()),
            max_text_tokens=int(flow_config.get("max_text_tokens", 64)),
            freeze_text=bool(flow_config.get("freeze_text", True)),
        ).to(self.device)
        condition.load_state_dict(condition_state, strict=True)
        for module in (flow, condition):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            module.eval()
        normalizer = build_normalizer(statistics, self.device)
        self._generation_flow = flow
        self._generation_normalizer = normalizer
        self._generation_condition_encoder = condition
        self._generation_sampler = DirectCouplingGenerationSampler(
            flow,
            condition,
            self.device,
            self.settings.flow_steps,
        )
        self._completion_sampler = AnyStreamGenerationSampler(
            flow,
            condition,
            self._vae,
            normalizer,
            self.device,
            self.settings.flow_steps,
        )

    def _ensure_language(self, load_adapter: bool) -> object:
        if self._language is None:
            from model.hoi_language.language_model import LLaDAContinuousPrefixModel

            dtype = (
                torch.bfloat16 if self.settings.model_dtype == "bf16" else torch.float16
            )
            self._language = (
                LLaDAContinuousPrefixModel(
                    model_path=self.settings.llada_model_path,
                    max_prompt_tokens=self.settings.max_prompt_tokens,
                    use_lora=self.settings.use_lora,
                    lora_rank=self.settings.lora_rank,
                    lora_alpha=self.settings.lora_alpha,
                    lora_dropout=self.settings.lora_dropout,
                    gradient_checkpointing=False,
                    use_chat_template=self.settings.use_chat_template,
                    answer_tokens=self.settings.generation_tokens,
                    torch_dtype=dtype,
                )
                .to(self.device)
                .eval()
            )
        if load_adapter and not self._language_adapter_loaded:
            payload = self._language_checkpoint()
            adapters = payload.get("language_adapter")
            if not isinstance(adapters, Mapping):
                raise ValueError("Unified HOI checkpoint lacks language adapter state")
            self._language.load_adapter_state_dict(adapters)
            self._language_adapter_loaded = True
        return self._language

    def _ensure_unified(self) -> UnifiedHOILanguageModel:
        if self._unified is not None:
            return self._unified
        self._ensure_caption_backbone()
        language = self._ensure_language(load_adapter=True)
        model = UnifiedHOILanguageModel(
            flow=self._caption_flow,
            language=language,
            slots=self.settings.slots,
            resampler_heads=self.settings.resampler_heads,
            resampler_depth=self.settings.resampler_depth,
            resampler_mlp_ratio=self.settings.resampler_mlp_ratio,
        ).to(self.device)
        bridge = self._language_checkpoint().get("bridge")
        if not isinstance(bridge, Mapping):
            raise ValueError("Unified HOI checkpoint lacks bridge state")
        model.load_bridge_state_dict(bridge)
        self._language_state = None
        self._unified = model.eval()
        return self._unified

    def _language_checkpoint(self) -> Mapping[str, object]:
        if self._language_state is not None:
            return self._language_state
        payload = torch.load(
            self.settings.language_checkpoint, map_location="cpu", weights_only=False
        )
        if not isinstance(payload, Mapping) or payload.get("training_mode") not in {
            "unified_hoi_language_v1",
            "unified_hoi_language_v2",
            "unified_hoi_language_v3",
        }:
            raise ValueError(
                f"Not a unified HOI-language checkpoint: {self.settings.language_checkpoint}"
            )
        saved_tokens = payload.get("answer_tokens")
        if (
            saved_tokens is not None
            and int(saved_tokens) != self.settings.generation_tokens
        ):
            raise ValueError(
                f"Language checkpoint uses {saved_tokens} answer tokens, app uses {self.settings.generation_tokens}"
            )
        self._language_state = payload
        return self._language_state

    def _caption(self, sample: DemoSample) -> str:
        model = self._ensure_unified()
        motion = torch.from_numpy(sample.normalized_motion).unsqueeze(0).to(self.device)
        lengths = torch.tensor([sample.length], device=self.device, dtype=torch.long)
        latents = encode_posterior_means(self._vae, motion)
        normalized = self._caption_normalizer.normalize(latents)
        stream_lengths = latent_lengths(lengths, self._vae.downsample_levels)
        prefix = model.encode_prefix(normalized, stream_lengths).detach()
        prompt = format_hoi_question(sample.object_category, CAPTION_PROMPT)
        return model.language.generate_answers(
            [prompt],
            prefix,
            generation_tokens=self.settings.generation_tokens,
            generation_steps=self.settings.language_generation_steps,
            temperature=self.settings.generation_temperature,
            cfg_scale=self.settings.generation_cfg_scale,
        )[0]

    def _ensure_renderer(self) -> PeriodicMeshRenderer:
        if self._renderer is None:
            self._renderer = PeriodicMeshRenderer(
                self.settings.data_root,
                self.settings.render_smplh_model_path,
                str(self.device),
                self.settings.render_fit_profile,
                self.settings.render_opengl_backend,
                self.settings.render_fps,
            )
        return self._renderer

    def _trim_cache(self, cache: OrderedDict[str, object], maximum: int = 8) -> None:
        while len(cache) > maximum:
            cache.popitem(last=False)

    def _artifact_stem(self, kind: str, category: str) -> str:
        safe_category = re.sub(r"[^a-zA-Z0-9_-]+", "_", category).strip("_") or "object"
        return f"{kind}_{safe_category}_{uuid.uuid4().hex[:10]}"


def _metadata(sample: DemoSample, detail: str) -> str:
    return (
        f"**Object:** {sample.object_category}  \n"
        f"**Frames:** {sample.length}  \n"
        f"**Source:** {detail}"
    )


def _conversation_prompt(message: str, history: Sequence[object]) -> str:
    turns: list[str] = []
    for item in list(history)[-4:]:
        if isinstance(item, Mapping):
            role = str(item.get("role", "user")).capitalize()
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                turns.append(f"{role}: {content.strip()}")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if item[0]:
                turns.append(f"User: {item[0]}")
            if item[1]:
                turns.append(f"Assistant: {item[1]}")
    if not turns:
        return message
    return (
        "Continue this conversation.\n"
        + "\n".join(turns)
        + f"\nUser: {message}\nAssistant:"
    )


def _configure_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
