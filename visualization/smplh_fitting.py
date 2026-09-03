# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/sample/joints2smpl.py
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def _load_prior(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    mean = torch.as_tensor(payload["mean"], dtype=torch.float32, device=device).reshape(1, -1)
    precision = torch.as_tensor(payload["precision"], dtype=torch.float32, device=device)
    return mean, precision


def _mahalanobis(value: torch.Tensor, mean: torch.Tensor, precision: torch.Tensor) -> torch.Tensor:
    return torch.square((value - mean) @ precision).sum()


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_smplh_model_root(model_path: str | Path, gender: str) -> Path:
    """Accept either a models root or the SMPL-H directory itself."""
    model_path = Path(model_path)
    expected = f"SMPLH_{gender.upper()}.pkl"
    if (model_path / expected).is_file():
        return model_path.parent
    if (model_path / "smplh" / expected).is_file():
        return model_path
    raise FileNotFoundError(
        f"Could not find {expected} in {model_path} or {model_path / 'smplh'}"
    )


def fit_smplh_sequence(
    joints: np.ndarray,
    model_path: str | Path,
    assets_path: str | Path,
    gender: str = "neutral",
    device: str = "auto",
    camera_rounds: int = 2,
    body_rounds: int = 5,
    hand_steps: int = 100,
    optimize_betas: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        import smplx
    except ImportError as error:
        raise RuntimeError("Mesh rendering requires smplx; install requirements.txt") from error

    device_object = _resolve_device(device)
    model_path = Path(model_path)
    assets_path = Path(assets_path)
    model_root = resolve_smplh_model_root(model_path, gender)
    if joints.ndim != 3 or joints.shape[1:] != (52, 3):
        raise ValueError(f"Expected joints shaped [time, 52, 3], got {joints.shape}")

    target = torch.as_tensor(joints, dtype=torch.float32, device=device_object)
    frames = target.shape[0]
    model = smplx.create(
        str(model_root),
        model_type="smplh",
        gender=gender,
        use_pca=False,
        ext="pkl",
        flat_hand_mean=False,
        batch_size=frames,
    ).to(device_object)
    model.eval()
    body_mean, body_precision = _load_prior(assets_path / "priors" / "body_prior.pkl", device_object)
    left_mean, left_precision = _load_prior(assets_path / "priors" / "lh_prior.pkl", device_object)
    right_mean, right_precision = _load_prior(assets_path / "priors" / "rh_prior.pkl", device_object)
    hand_mean = torch.as_tensor(np.load(assets_path / "hand_mean.npy"), dtype=torch.float32, device=device_object)

    body_pose = torch.zeros(frames, 63, device=device_object, requires_grad=True)
    global_orient = torch.zeros(frames, 3, device=device_object, requires_grad=True)
    left_hand_pose = torch.zeros(frames, 45, device=device_object, requires_grad=True)
    right_hand_pose = torch.zeros(frames, 45, device=device_object, requires_grad=True)
    # Generated 52-joint predictions do not contain trustworthy SMPL-H shape
    # parameters.  Paper rendering can therefore keep this fixed at the
    # canonical neutral shape instead of absorbing pose error into body size.
    betas = torch.zeros(
        1, 10, device=device_object, requires_grad=bool(optimize_betas)
    )
    def forward_output(pose: torch.Tensor | None = None):
        return model(
            body_pose=body_pose if pose is None else pose,
            global_orient=global_orient,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            betas=betas.expand(frames, -1),
            transl=translation,
        )

    with torch.no_grad():
        initial = model(
            body_pose=body_pose,
            global_orient=global_orient,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            betas=betas.expand(frames, -1),
        ).joints[:, :52]
    torso = [1, 2, 16, 17]
    translation = (target[:, torso].mean(dim=1) - initial[:, torso].mean(dim=1)).detach().requires_grad_(True)

    camera_optimizer = torch.optim.LBFGS(
        [translation, global_orient], max_iter=100, lr=1e-2, line_search_fn="strong_wolfe"
    )
    for _ in range(camera_rounds):
        def camera_closure() -> torch.Tensor:
            camera_optimizer.zero_grad()
            prediction = forward_output().joints[:, torso]
            loss = 100.0 * torch.square(prediction - target[:, torso]).sum()
            loss.backward()
            return loss
        camera_optimizer.step(camera_closure)

    body_parameters = [
        body_pose,
        global_orient,
        left_hand_pose,
        right_hand_pose,
        translation,
    ]
    if optimize_betas:
        body_parameters.append(betas)
    body_optimizer = torch.optim.LBFGS(
        body_parameters,
        max_iter=100,
        lr=1e-2,
        line_search_fn="strong_wolfe",
    )
    for _ in range(body_rounds):
        def body_closure() -> torch.Tensor:
            body_optimizer.zero_grad()
            prediction = forward_output().joints[:, :52]
            joint_loss = 100.0 * torch.square(prediction - target).sum()
            prior_loss = _mahalanobis(body_pose, body_mean, body_precision)
            prior_loss = prior_loss + _mahalanobis(left_hand_pose + hand_mean[:45], left_mean, left_precision)
            prior_loss = prior_loss + _mahalanobis(right_hand_pose + hand_mean[45:], right_mean, right_precision)
            prior_loss = prior_loss + torch.square(body_pose).sum() + torch.square(global_orient).sum()
            loss = joint_loss + prior_loss + 5.0 * torch.square(betas).sum()
            loss.backward()
            return loss
        body_optimizer.step(body_closure)

    arm_indices = list(range(57, 63))
    base_pose = body_pose.detach().clone()
    arm_pose = base_pose[:, arm_indices].clone().requires_grad_(True)
    hand_optimizer = torch.optim.Adam(
        [
            {"params": arm_pose, "lr": 1e-2},
            {"params": left_hand_pose, "lr": 1e-1},
            {"params": right_hand_pose, "lr": 1e-1},
        ]
    )
    for _ in range(hand_steps):
        hand_optimizer.zero_grad()
        hand_body_pose = base_pose.clone()
        hand_body_pose[:, arm_indices] = arm_pose
        prediction = model(
            body_pose=hand_body_pose,
            global_orient=global_orient.detach(),
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            betas=betas.detach().expand(frames, -1),
            transl=translation.detach(),
        ).joints[:, :52]
        hand_loss = torch.square(prediction[:, 22:] - target[:, 22:]).sum()
        prior_loss = _mahalanobis(left_hand_pose + hand_mean[:45], left_mean, left_precision)
        prior_loss = prior_loss + _mahalanobis(right_hand_pose + hand_mean[45:], right_mean, right_precision)
        loss = hand_loss + 0.01 * prior_loss + 0.1 * torch.square(arm_pose - base_pose[:, arm_indices]).sum()
        loss.backward()
        hand_optimizer.step()

    with torch.no_grad():
        final_body_pose = base_pose.clone()
        final_body_pose[:, arm_indices] = arm_pose
        vertices = model(
            body_pose=final_body_pose,
            global_orient=global_orient,
            left_hand_pose=left_hand_pose,
            right_hand_pose=right_hand_pose,
            betas=betas.expand(frames, -1),
            transl=translation,
        ).vertices
    return vertices.detach().cpu().numpy(), np.asarray(model.faces, dtype=np.int32)
