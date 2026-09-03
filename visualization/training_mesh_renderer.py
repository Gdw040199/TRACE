# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/sample/generate.py and render/mesh_viz.py
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from geometry import rotation_6d_to_matrix
from model.latent_hoi.layout import HOIStreamLayout

from .mesh_render import (
    GENERATED_BODY_COLOR,
    GENERATED_HAND_COLOR,
    GENERATED_OBJECT_COLOR,
    OBSERVED_HUMAN_COLOR,
    OBSERVED_OBJECT_COLOR,
    render_mesh_comparison,
    render_mesh_prediction,
)
from .smplh_fitting import fit_smplh_sequence


LIGHT_LAYOUT = HOIStreamLayout()


class PeriodicMeshRenderer:
    def __init__(
        self,
        data_root: str | Path,
        smplh_model_path: str | Path,
        device: str,
        fit_profile: str = "fast",
        opengl_backend: str = "egl",
        fps: int = 30,
    ) -> None:
        if fit_profile not in {"fast", "light"}:
            raise ValueError(f"Unsupported mesh fitting profile: {fit_profile}")
        self.data_root = Path(data_root)
        self.smplh_model_path = Path(smplh_model_path)
        self.assets_path = Path(__file__).resolve().parent / "assets"
        self.device = device
        self.gender = "neutral"
        self.fit_profile = fit_profile
        self.opengl_backend = opengl_backend
        self.fps = fps
        self._hand_vertex_mask: np.ndarray | None = None
        self._validate_environment()

    def _validate_environment(self) -> None:
        if not self.smplh_model_path.exists():
            raise FileNotFoundError(
                f"SMPL-H model directory is missing: {self.smplh_model_path}"
            )
        required_assets = (
            self.assets_path / "hand_mean.npy",
            self.assets_path / "priors" / "body_prior.pkl",
            self.assets_path / "priors" / "lh_prior.pkl",
            self.assets_path / "priors" / "rh_prior.pkl",
        )
        missing = [str(path) for path in required_assets if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"LIGHT SMPL-H fitting assets are missing: {', '.join(missing)}"
            )
        try:
            import imageio  # noqa: F401
            import pyrender  # noqa: F401
            import smplx  # noqa: F401
            import trimesh  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Periodic mesh rendering requires the packages in requirements.txt"
            ) from error

    @staticmethod
    def _human_joints(motion: np.ndarray) -> np.ndarray:
        return np.concatenate((motion[..., :66], motion[..., 66:156]), axis=-1).reshape(
            -1, 52, 3
        )

    def _object_mesh_path(self, collection: str, sequence_name: str) -> Path:
        if "_" not in sequence_name:
            raise ValueError(
                f"Cannot infer the object name from sequence: {sequence_name}"
            )
        object_name = sequence_name.rsplit("_", 1)[1]
        dataset_name = sequence_name.rsplit("_", 1)[0].split("_")[0]
        candidates = (
            self.data_root
            / collection
            / "objects"
            / object_name
            / f"{object_name}.obj",
            self.data_root
            / dataset_name
            / "objects"
            / object_name
            / f"{object_name}.obj",
        )
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"LIGHT object mesh is missing. Checked: {', '.join(map(str, candidates))}"
        )

    @staticmethod
    def _load_object_vertices(path: Path) -> tuple[np.ndarray, np.ndarray]:
        import trimesh

        mesh = trimesh.load(path)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"LIGHT object asset must load as a single Trimesh: {path}")
        return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(
            mesh.faces, dtype=np.int32
        )

    @staticmethod
    def _transform_object(vertices: np.ndarray, motion: np.ndarray) -> np.ndarray:
        rotations = rotation_6d_to_matrix(
            torch.from_numpy(
                motion[
                    ..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end
                ]
            ).float()
        ).numpy()
        translations = motion[
            ..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end
        ]
        return (
            np.matmul(vertices[None], np.transpose(rotations, (0, 2, 1)))
            + translations[:, None, :]
        )

    def _fit_schedule(self) -> tuple[int, int, int]:
        return (10, 100, 1000) if self.fit_profile == "light" else (2, 5, 100)

    def _fit_body(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        camera_rounds, body_rounds, hand_steps = self._fit_schedule()
        return fit_smplh_sequence(
            joints,
            self.smplh_model_path,
            self.assets_path,
            self.gender,
            self.device,
            camera_rounds,
            body_rounds,
            hand_steps,
            optimize_betas=False,
        )

    def render(
        self,
        target: np.ndarray,
        reconstruction: np.ndarray,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
    ) -> Path:
        object_vertices, object_faces = self._load_object_vertices(
            self._object_mesh_path(collection, sequence_name)
        )
        target_object = self._transform_object(object_vertices, target)
        reconstruction_object = self._transform_object(object_vertices, reconstruction)
        target_body, body_faces = self._fit_body(self._human_joints(target))
        reconstruction_body, _ = self._fit_body(
            self._human_joints(reconstruction)
        )
        return render_mesh_comparison(
            target_body,
            reconstruction_body,
            body_faces,
            target_object,
            reconstruction_object,
            object_faces,
            output_path,
            fps=self.fps,
            backend=self.opengl_backend,
        )

    def render_prediction(
        self,
        prediction: np.ndarray,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
        caption: str,
    ) -> Path:
        object_vertices, object_faces = self._load_object_vertices(
            self._object_mesh_path(collection, sequence_name)
        )
        return self._render_prediction_mesh(
            prediction,
            object_vertices,
            object_faces,
            output_path,
            caption,
        )

    def render_external_prediction(
        self,
        prediction: np.ndarray,
        mesh_path: str | Path,
        output_path: str | Path,
        caption: str,
    ) -> Path:
        object_vertices, object_faces = self._load_object_vertices(Path(mesh_path))
        return self._render_prediction_mesh(
            prediction,
            object_vertices,
            object_faces,
            output_path,
            caption,
        )

    def render_completion(
        self,
        prediction: np.ndarray,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
        caption: str,
        task_name: str,
    ) -> Path:
        object_vertices, object_faces = self._load_object_vertices(
            self._object_mesh_path(collection, sequence_name)
        )
        return self._render_prediction_mesh(
            prediction,
            object_vertices,
            object_faces,
            output_path,
            caption,
            completion_task=task_name,
        )

    def _render_prediction_mesh(
        self,
        prediction: np.ndarray,
        object_vertices: np.ndarray,
        object_faces: np.ndarray,
        output_path: str | Path,
        caption: str,
        completion_task: str | None = None,
    ) -> Path:
        prediction_object = self._transform_object(object_vertices, prediction)
        prediction_body, body_faces = self._fit_body(
            self._human_joints(prediction)
        )
        render_options: dict[str, object] = {}
        if completion_task is not None:
            body_vertex_colors, object_color, subtitle = self._completion_style(
                completion_task,
                prediction_body.shape[1],
            )
            render_options = {
                "body_vertex_colors": body_vertex_colors,
                "object_color": object_color,
                "subtitle": subtitle,
            }
        return render_mesh_prediction(
            prediction_body,
            body_faces,
            prediction_object,
            object_faces,
            output_path,
            caption,
            fps=self.fps,
            backend=self.opengl_backend,
            **render_options,
        )

    def _completion_style(
        self,
        task_name: str,
        vertices: int,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        hand_mask = self._load_hand_vertex_mask(vertices)
        if task_name == "body_hand_to_object":
            colors = np.tile(OBSERVED_HUMAN_COLOR, (vertices, 1))
            return colors, GENERATED_OBJECT_COLOR, "Gray = observed | Pink object = completed"
        if task_name == "body_object_to_hand":
            colors = np.tile(OBSERVED_HUMAN_COLOR, (vertices, 1))
            colors[hand_mask] = GENERATED_HAND_COLOR
            return colors, OBSERVED_OBJECT_COLOR, "Gray = observed | Magenta hands = completed"
        if task_name == "hand_object_to_body":
            colors = np.tile(GENERATED_BODY_COLOR, (vertices, 1))
            colors[hand_mask] = OBSERVED_HUMAN_COLOR
            return colors, OBSERVED_OBJECT_COLOR, "Gray = observed | Teal body = completed"
        raise ValueError(f"Unsupported stream-completion route: {task_name}")

    def _load_hand_vertex_mask(self, vertices: int) -> np.ndarray:
        if self._hand_vertex_mask is not None:
            if self._hand_vertex_mask.shape != (vertices,):
                raise ValueError(
                    "Cached SMPL-H hand mask does not match the fitted mesh vertices"
                )
            return self._hand_vertex_mask
        mask_path = self.assets_path / "smplh_hand_mask.npy"
        if mask_path.is_file():
            mask = np.asarray(np.load(mask_path, allow_pickle=False), dtype=bool)
        else:
            import pickle

            candidates = (
                self.smplh_model_path / "smplh" / "SMPLH_NEUTRAL.pkl",
                self.smplh_model_path / "SMPLH_NEUTRAL.pkl",
            )
            model_path = next((path for path in candidates if path.is_file()), None)
            if model_path is None:
                raise FileNotFoundError(
                    "Cannot derive the completion hand colors because "
                    f"SMPLH_NEUTRAL.pkl was not found under {self.smplh_model_path}"
                )
            with model_path.open("rb") as handle:
                payload = pickle.load(handle, encoding="latin1")
            weights = np.asarray(payload["weights"], dtype=np.float32)
            if weights.ndim != 2 or weights.shape[1] < 52:
                raise ValueError(f"Unexpected SMPL-H skinning weights: {weights.shape}")
            mask = weights[:, 22:52].sum(axis=1) >= 0.5
        if mask.shape != (vertices,) or not mask.any() or mask.all():
            raise ValueError(
                f"SMPL-H hand mask must select a strict subset of {vertices} vertices"
            )
        self._hand_vertex_mask = mask
        return mask

    def render_input(
        self,
        motion: np.ndarray,
        collection: str,
        sequence_name: str,
        output_path: str | Path,
    ) -> Path:
        object_vertices, object_faces = self._load_object_vertices(
            self._object_mesh_path(collection, sequence_name)
        )
        object_motion = self._transform_object(object_vertices, motion)
        body, body_faces = self._fit_body(self._human_joints(motion))
        return render_mesh_prediction(
            body,
            body_faces,
            object_motion,
            object_faces,
            output_path,
            None,
            fps=self.fps,
            backend=self.opengl_backend,
        )
