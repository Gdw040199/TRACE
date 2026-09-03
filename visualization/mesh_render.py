# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/render/mesh_viz.py and render/mesh_utils.py
from __future__ import annotations

import os
import textwrap
from pathlib import Path

import numpy as np


BODY_COLOR = np.array([220, 232, 207, 255], dtype=np.uint8)
OBJECT_COLOR = np.array([243, 181, 190, 255], dtype=np.uint8)
OBSERVED_HUMAN_COLOR = np.array([208, 212, 213, 255], dtype=np.uint8)
OBSERVED_OBJECT_COLOR = np.array([188, 194, 197, 255], dtype=np.uint8)
GENERATED_OBJECT_COLOR = np.array([233, 168, 175, 255], dtype=np.uint8)
GENERATED_HAND_COLOR = np.array([217, 130, 175, 255], dtype=np.uint8)
GENERATED_BODY_COLOR = np.array([120, 185, 179, 255], dtype=np.uint8)
GROUND_COLOR = np.array([183, 192, 194, 255], dtype=np.uint8)
GROUND_LIGHT_COLOR = np.array([231, 235, 236, 255], dtype=np.uint8)
BACKGROUND_COLOR = np.array([255, 255, 255, 255], dtype=np.uint8)


def _load_rendering_modules(backend: str):
    os.environ.setdefault("PYOPENGL_PLATFORM", backend)
    _ensure_pyrender_numpy_compatibility()
    try:
        import imageio
        import pyrender
        import trimesh
    except ImportError as error:
        raise RuntimeError(
            "Mesh rendering requires the packages in requirements.txt"
        ) from error
    return imageio, pyrender, trimesh


def _ensure_pyrender_numpy_compatibility() -> None:
    if "infty" not in np.__dict__:
        setattr(np, "infty", np.inf)


def _body_alignment(
    body: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    lower = body.min(axis=(0, 1))
    upper = body.max(axis=(0, 1))
    offset = np.array(
        [(lower[0] + upper[0]) * 0.5, lower[1], (lower[2] + upper[2]) * 0.5]
    )
    plane_mins = (float(lower[0]), float(upper[0]), float(lower[2]), float(upper[2]))
    return offset, plane_mins


def _align_to_body(
    body: np.ndarray, obj: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    offset, _ = _body_alignment(body)
    aligned_body = body - offset
    aligned_object = obj - offset
    combined = np.concatenate(
        (aligned_body.reshape(-1, 3), aligned_object.reshape(-1, 3)),
        axis=0,
    )
    plane_mins = (
        float(combined[:, 0].min()),
        float(combined[:, 0].max()),
        float(combined[:, 2].min()),
        float(combined[:, 2].max()),
    )
    return aligned_body, aligned_object, plane_mins


def _checkerboard_ground(trimesh, plane_mins: tuple[float, float, float, float]):
    min_x, max_x, min_z, max_z = plane_mins
    width = max(1.6 * (max_x - min_x), 2.4)
    depth = max(1.6 * (max_z - min_z), 2.4)
    columns = min(max(int(np.ceil(width / 0.45)), 6), 14)
    rows = min(max(int(np.ceil(depth / 0.45)), 6), 14)
    tile_width = width / columns
    tile_depth = depth / rows
    tiles = []
    for column in range(columns):
        for row in range(rows):
            center = [
                -0.5 * width + (column + 0.5) * tile_width,
                -0.5 * depth + (row + 0.5) * tile_depth,
                0.0,
            ]
            transform = trimesh.transformations.translation_matrix(center)
            tile = trimesh.primitives.Box(
                extents=[tile_width * 1.004, tile_depth * 1.004, 0.000002],
                transform=transform,
            )
            tile.visual.face_colors = (
                GROUND_LIGHT_COLOR if (column + row) % 2 == 0 else GROUND_COLOR
            )
            tiles.append(tile)
    return tiles


def _camera_pose(trimesh) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = np.array([0.0, 2.0, 2.5])
    rotation = trimesh.transformations.rotation_matrix(
        np.radians(-30.0), [1.0, 0.0, 0.0]
    )
    return pose @ rotation


def _raymond_lights(pyrender):
    thetas = np.pi * np.array([0.0, 2.0 / 6.0, 1.0 / 2.0])
    phis = np.pi * np.array([1.0 / 3.0, 2.0 / 3.0, 1.0 / 2.0])
    nodes = []
    for phi, theta in zip(phis, thetas):
        z_axis = np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
        )
        z_axis = z_axis / np.linalg.norm(z_axis)
        x_axis = np.array([-z_axis[1], z_axis[0], 0.0])
        if np.linalg.norm(x_axis) == 0:
            x_axis = np.array([1.0, 0.0, 0.0])
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        matrix = np.eye(4)
        matrix[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
        nodes.append(
            pyrender.Node(
                light=pyrender.DirectionalLight(color=np.ones(3), intensity=5.0 / 3.0),
                matrix=matrix,
            )
        )
    return nodes


def _render_frame(
    pyrender,
    trimesh,
    renderer,
    body_vertices: np.ndarray,
    body_faces: np.ndarray,
    object_vertices: np.ndarray,
    object_faces: np.ndarray,
    plane_mins: tuple[float, float, float, float],
    width: int,
    height: int,
    body_color: np.ndarray = BODY_COLOR,
    object_color: np.ndarray = OBJECT_COLOR,
    body_vertex_colors: np.ndarray | None = None,
) -> np.ndarray:
    scene = pyrender.Scene(bg_color=BACKGROUND_COLOR)
    body = trimesh.Trimesh(vertices=body_vertices, faces=body_faces, process=False)
    if body_vertex_colors is None:
        body.visual.vertex_colors = np.tile(body_color, (len(body.vertices), 1))
    else:
        colors = np.asarray(body_vertex_colors, dtype=np.uint8)
        if colors.shape != (len(body.vertices), 4):
            raise ValueError(
                f"body_vertex_colors must have shape {(len(body.vertices), 4)}, "
                f"got {colors.shape}"
            )
        body.visual.vertex_colors = colors
    obj = trimesh.Trimesh(vertices=object_vertices, faces=object_faces, process=False)
    obj.visual.vertex_colors = np.tile(object_color, (len(obj.vertices), 1))
    scene.add(pyrender.Mesh.from_trimesh(obj, smooth=False), name="static-mesh-00")
    scene.add(pyrender.Mesh.from_trimesh(body, smooth=False), name="static-mesh-01")
    camera = pyrender.PerspectiveCamera(
        yfov=np.pi / 3.0, aspectRatio=float(width) / height
    )
    scene.add(camera, pose=_camera_pose(trimesh), name="pc-camera")
    ground = pyrender.Mesh.from_trimesh(
        _checkerboard_ground(trimesh, plane_mins), smooth=False
    )
    ground_pose = trimesh.transformations.rotation_matrix(
        np.radians(90.0), [1.0, 0.0, 0.0]
    )
    scene.add(ground, pose=ground_pose, name="ground_plane")
    for light in _raymond_lights(pyrender):
        scene.add_node(light)
    flags = pyrender.constants.RenderFlags.SHADOWS_DIRECTIONAL
    return renderer.render(scene, flags=flags)[0]


def render_mesh_comparison(
    target_body: np.ndarray,
    reconstruction_body: np.ndarray,
    body_faces: np.ndarray,
    target_object: np.ndarray,
    reconstruction_object: np.ndarray,
    object_faces: np.ndarray,
    output_path: str | Path,
    fps: int = 30,
    width: int = 512,
    height: int = 512,
    backend: str = "egl",
) -> Path:
    imageio, pyrender, trimesh = _load_rendering_modules(backend)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_body, target_object, target_plane = _align_to_body(
        target_body, target_object
    )
    reconstruction_body, reconstruction_object, reconstruction_plane = _align_to_body(
        reconstruction_body, reconstruction_object
    )
    renderer = pyrender.OffscreenRenderer(width, height)
    try:
        with imageio.get_writer(output_path, fps=fps) as writer:
            for frame_index in range(target_body.shape[0]):
                target_frame = _render_frame(
                    pyrender,
                    trimesh,
                    renderer,
                    target_body[frame_index],
                    body_faces,
                    target_object[frame_index],
                    object_faces,
                    target_plane,
                    width,
                    height,
                )
                reconstruction_frame = _render_frame(
                    pyrender,
                    trimesh,
                    renderer,
                    reconstruction_body[frame_index],
                    body_faces,
                    reconstruction_object[frame_index],
                    object_faces,
                    reconstruction_plane,
                    width,
                    height,
                )
                writer.append_data(
                    np.concatenate((target_frame, reconstruction_frame), axis=1)
                )
    finally:
        renderer.delete()
    return output_path


def _caption_frame(
    frame: np.ndarray,
    caption: str,
    subtitle: str | None = None,
    caption_label: str = "Text",
) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError(
            "Prediction captions require Pillow; install requirements.txt"
        ) from error
    header_height = 112 if subtitle else 64
    header = Image.new("RGB", (frame.shape[1], header_height), color=(255, 255, 255))
    text = textwrap.fill(
        f"{caption_label}: {caption}", width=74, max_lines=2, placeholder="..."
    )
    draw = ImageDraw.Draw(header)
    draw.multiline_text(
        (12, 8), text, fill=(20, 20, 20), font=ImageFont.load_default(), spacing=4
    )
    if subtitle:
        subtitle_text = textwrap.fill(
            subtitle, width=74, max_lines=2, placeholder="..."
        )
        draw.multiline_text(
            (12, header_height - 34),
            subtitle_text,
            fill=(24, 121, 135),
            font=ImageFont.load_default(),
            spacing=2,
        )
    return np.concatenate((np.asarray(header), frame[..., :3]), axis=0)


def render_mesh_prediction(
    body: np.ndarray,
    body_faces: np.ndarray,
    object_vertices: np.ndarray,
    object_faces: np.ndarray,
    output_path: str | Path,
    caption: str | None,
    fps: int = 30,
    width: int = 512,
    height: int = 512,
    backend: str = "egl",
    body_color: np.ndarray = BODY_COLOR,
    object_color: np.ndarray = OBJECT_COLOR,
    body_vertex_colors: np.ndarray | None = None,
    subtitle: str | None = None,
    caption_label: str = "Text",
) -> Path:
    imageio, pyrender, trimesh = _load_rendering_modules(backend)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    body, object_vertices, plane_mins = _align_to_body(body, object_vertices)
    renderer = pyrender.OffscreenRenderer(width, height)
    try:
        with imageio.get_writer(output_path, fps=fps, macro_block_size=16) as writer:
            for frame_index in range(body.shape[0]):
                frame = _render_frame(
                    pyrender,
                    trimesh,
                    renderer,
                    body[frame_index],
                    body_faces,
                    object_vertices[frame_index],
                    object_faces,
                    plane_mins,
                    width,
                    height,
                    body_color=body_color,
                    object_color=object_color,
                    body_vertex_colors=body_vertex_colors,
                )
                writer.append_data(
                    frame
                    if caption is None
                    else _caption_frame(
                        frame,
                        caption,
                        subtitle=subtitle,
                        caption_label=caption_label,
                    )
                )
    finally:
        renderer.delete()
    return output_path
