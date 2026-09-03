# App configuration adapted from the project's generation and unified-HOI evaluation entry points.
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DemoSettings:
    project_root: Path
    dataset: str
    split: str
    data_root: Path
    vae_checkpoint: Path
    generation_checkpoint: Path
    generation_flow_config_path: Path
    generation_latent_statistics: Path | None
    flow_checkpoint: Path
    flow_config_path: Path
    latent_statistics: Path | None
    language_checkpoint: Path
    llada_model_path: Path
    text_model_path: Path
    output_dir: Path
    device: str
    max_frames: int
    flow_steps: int
    language_generation_steps: int
    generation_tokens: int
    generation_temperature: float
    generation_cfg_scale: float
    max_prompt_tokens: int
    use_lora: bool
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    use_chat_template: bool
    model_dtype: str
    slots: int
    resampler_heads: int
    resampler_depth: int
    resampler_mlp_ratio: float
    render_smplh_model_path: Path
    render_fit_profile: str
    render_opengl_backend: str
    render_fps: int
    upload_max_mib: int
    server_name: str
    server_port: int
    share: bool

    @classmethod
    def load(cls, path: str | Path) -> "DemoSettings":
        config_path = Path(path).resolve()
        app = _read_object(config_path)
        project_root = config_path.parent.parent
        unified_path = _resolve(project_root, _required(app, "unified_config"))
        unified = _read_object(unified_path)
        flow_path = _resolve(
            project_root, str(app.get("flow_config", unified.get("flow_config", "")))
        )
        flow = _read_object(flow_path)
        generation_flow_path = _resolve(
            project_root,
            str(app.get("generation_config", app.get("flow_config", flow_path))),
        )
        generation_flow = _read_object(generation_flow_path)

        def value(name: str, default: Any = None) -> Any:
            if name in app:
                return app[name]
            if name in unified:
                return unified[name]
            if name in flow:
                return flow[name]
            return default

        latent_statistics = value("latent_statistics")
        generation_latent_statistics = app.get(
            "generation_latent_statistics",
            generation_flow.get("latent_statistics"),
        )
        generation_checkpoint = app.get(
            "generation_checkpoint",
            unified.get("flow_checkpoint"),
        )
        if generation_checkpoint is None or generation_checkpoint == "":
            raise ValueError("Demo configuration requires generation_checkpoint")
        return cls(
            project_root=project_root,
            dataset=str(value("dataset", "omomo")),
            split=str(value("split", "test")),
            data_root=_resolve(project_root, str(_required_value(value, "data_root"))),
            vae_checkpoint=_resolve(
                project_root, str(_required_value(value, "vae_checkpoint"))
            ),
            generation_checkpoint=_resolve(
                project_root,
                str(generation_checkpoint),
            ),
            generation_flow_config_path=generation_flow_path,
            generation_latent_statistics=None
            if not generation_latent_statistics
            else _resolve(project_root, str(generation_latent_statistics)),
            flow_checkpoint=_resolve(
                project_root, str(_required_value(value, "flow_checkpoint"))
            ),
            flow_config_path=flow_path,
            latent_statistics=None
            if not latent_statistics
            else _resolve(project_root, str(latent_statistics)),
            language_checkpoint=_resolve(
                project_root, str(_required(app, "language_checkpoint"))
            ),
            llada_model_path=_resolve(
                project_root, str(_required_value(value, "llada_model_path"))
            ),
            text_model_path=_resolve(
                project_root, str(_required_value(value, "text_model_path"))
            ),
            output_dir=_resolve(
                project_root, str(value("demo_output_dir", "outputs/unified_hoi/demo"))
            ),
            device=str(value("device", "cuda")),
            max_frames=int(value("max_frames", 300)),
            flow_steps=int(
                app.get("flow_steps", generation_flow.get("generation_steps", 32))
            ),
            language_generation_steps=int(
                app.get(
                    "language_generation_steps", unified.get("generation_steps", 48)
                )
            ),
            generation_tokens=int(value("generation_tokens", 48)),
            generation_temperature=float(value("generation_temperature", 0.0)),
            generation_cfg_scale=float(value("generation_cfg_scale", 0.0)),
            max_prompt_tokens=int(value("max_prompt_tokens", 96)),
            use_lora=bool(value("use_lora", True)),
            lora_rank=int(value("lora_rank", 8)),
            lora_alpha=int(value("lora_alpha", 16)),
            lora_dropout=float(value("lora_dropout", 0.05)),
            use_chat_template=bool(value("use_chat_template", True)),
            model_dtype=str(value("model_dtype", "bf16")),
            slots=int(value("slots", 32)),
            resampler_heads=int(value("resampler_heads", 8)),
            resampler_depth=int(value("resampler_depth", 2)),
            resampler_mlp_ratio=float(value("resampler_mlp_ratio", 4.0)),
            render_smplh_model_path=_resolve(
                project_root, str(value("render_smplh_model_path", "models"))
            ),
            render_fit_profile=str(value("render_fit_profile", "fast")),
            render_opengl_backend=str(value("render_opengl_backend", "egl")),
            render_fps=int(value("render_fps", 30)),
            upload_max_mib=int(value("upload_max_mib", 128)),
            server_name=str(value("server_name", "0.0.0.0")),
            server_port=int(value("server_port", 7860)),
            share=bool(value("share", False)),
        )

    def flow_config(self) -> dict[str, object]:
        return _read_object(self.flow_config_path)

    def generation_flow_config(self) -> dict[str, object]:
        return _read_object(self.generation_flow_config_path)


def _read_object(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing configuration: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration must contain a JSON object: {path}")
    return payload


def _required(payload: dict[str, object], name: str) -> object:
    value = payload.get(name)
    if value is None or value == "":
        raise ValueError(f"Demo configuration requires {name}")
    return value


def _required_value(getter: object, name: str) -> object:
    if not callable(getter):
        raise TypeError("Demo configuration getter is not callable")
    value = getter(name)
    if value is None or value == "":
        raise ValueError(f"Demo configuration requires {name}")
    return value


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()
