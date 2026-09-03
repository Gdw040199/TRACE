# Project joint renderer following LIGHT's body-object visualization layout.
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from geometry import rotation_6d_to_matrix
from model.latent_hoi.layout import HOIStreamLayout


BODY_EDGES = (
    (0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8),
    (6, 9), (7, 10), (8, 11), (9, 12), (9, 13), (9, 14), (12, 15),
    (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21),
)
LIGHT_LAYOUT = HOIStreamLayout()


def _human_joints(motion: np.ndarray) -> np.ndarray:
    return np.concatenate((motion[..., :66], motion[..., 66:156]), axis=-1).reshape(-1, 52, 3)


def _object_axes(motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = rotation_6d_to_matrix(
        torch.from_numpy(motion[..., LIGHT_LAYOUT.object_start : LIGHT_LAYOUT.object_rotation_end]).float()
    ).numpy()
    return motion[..., LIGHT_LAYOUT.object_rotation_end : LIGHT_LAYOUT.object_end], rotation


def _limits(*motions: np.ndarray) -> tuple[np.ndarray, float]:
    points = np.concatenate([_human_joints(motion).reshape(-1, 3) for motion in motions], axis=0)
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) * 0.5
    radius = max(float((upper - lower).max()) * 0.6, 0.5)
    return center, radius


def _draw_pose(axis, motion: np.ndarray, index: int, center: np.ndarray, radius: float, title: str) -> None:
    joints = _human_joints(motion)[index]
    origins, rotations = _object_axes(motion)
    axis.clear()
    for start, end in BODY_EDGES:
        axis.plot(*joints[[start, end]].T, color="#d99f00", linewidth=2.0)
    axis.scatter(*joints[:22].T, color="#d99f00", s=12)
    axis.scatter(*joints[22:].T, color="#ba4d73", s=10)
    origin = origins[index]
    for direction, color in zip(rotations[index].T, ("#d1495b", "#00798c", "#30638e")):
        axis.plot(*np.stack((origin, origin + direction * radius * 0.2)).T, color=color, linewidth=2.0)
    axis.scatter(*origin, color="#ba4d73", s=32)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))
    axis.set_title(title)
    axis.view_init(elev=18, azim=-62)


def render_skeleton_comparison(
    target: np.ndarray,
    reconstruction: np.ndarray,
    output_path: str | Path,
    fps: int = 30,
) -> Path:
    from matplotlib import animation
    from matplotlib import pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    center, radius = _limits(target, reconstruction)
    figure = plt.figure(figsize=(10, 5), constrained_layout=True)
    target_axis = figure.add_subplot(1, 2, 1, projection="3d")
    reconstruction_axis = figure.add_subplot(1, 2, 2, projection="3d")

    def draw(index: int):
        _draw_pose(target_axis, target, index, center, radius, f"Ground Truth | {index:04d}")
        _draw_pose(reconstruction_axis, reconstruction, index, center, radius, f"Reconstruction | {index:04d}")
        return target_axis, reconstruction_axis

    sequence = animation.FuncAnimation(figure, draw, frames=target.shape[0], interval=1000 / fps, blit=False)
    if output_path.suffix == ".mp4" and animation.FFMpegWriter.isAvailable():
        writer = animation.FFMpegWriter(fps=fps)
    else:
        output_path = output_path.with_suffix(".gif")
        writer = animation.PillowWriter(fps=fps)
    sequence.save(output_path, writer=writer)
    plt.close(figure)
    return output_path
