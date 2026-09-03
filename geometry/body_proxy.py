# Adapted from LIGHT's 22-joint skeleton layout and InterDiff's articulated collision-proxy convention.
from __future__ import annotations

from dataclasses import dataclass

import torch


BODY_JOINT_COUNT = 22
HAND_JOINT_COUNT = 30
TOTAL_JOINT_COUNT = BODY_JOINT_COUNT + HAND_JOINT_COUNT

# The first 22 joints follow the global-body layout used by LIGHT's 195-D motion representation.
BODY_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 4),
    (2, 5),
    (3, 6),
    (4, 7),
    (5, 8),
    (6, 9),
    (7, 10),
    (8, 11),
    (9, 12),
    (9, 13),
    (9, 14),
    (12, 15),
    (13, 16),
    (14, 17),
    (16, 18),
    (17, 19),
    (18, 20),
    (19, 21),
)

# Each hand stores 15 ordered joints. Midpoints along the fingers make contact anchors denser
# without assuming that contact only occurs at the provided joint centers.
HAND_FINGER_EDGES: tuple[tuple[int, int], ...] = tuple(
    (finger_start + offset, finger_start + offset + 1)
    for finger_start in range(0, 15, 3)
    for offset in range(2)
)

TORSO_JOINTS = frozenset((0, 3, 6, 9, 12, 13, 14, 15, 16))


@dataclass(frozen=True)
class BodyProxyRadii:
    body_radius_m: float = 0.045
    torso_radius_m: float = 0.100
    hand_radius_m: float = 0.018


def build_full_body_anchors(
    joints: torch.Tensor,
    radii: BodyProxyRadii,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return joint, body-bone, and hand-finger anchors with proxy surface radii."""
    if joints.shape[-2:] != (TOTAL_JOINT_COUNT, 3):
        raise ValueError(f"Expected joints [..., {TOTAL_JOINT_COUNT}, 3], got {tuple(joints.shape)}")

    body_joints = joints[..., :BODY_JOINT_COUNT, :]
    body_parent = torch.tensor([edge[0] for edge in BODY_EDGES], device=joints.device)
    body_child = torch.tensor([edge[1] for edge in BODY_EDGES], device=joints.device)
    starts = body_joints.index_select(-2, body_parent)
    ends = body_joints.index_select(-2, body_child)
    body_midpoints = (starts + ends) * 0.5

    hand_midpoints = []
    for hand_offset in (BODY_JOINT_COUNT, BODY_JOINT_COUNT + 15):
        hand_indices = torch.tensor(
            [hand_offset + index for edge in HAND_FINGER_EDGES for index in edge],
            device=joints.device,
        ).reshape(-1, 2)
        hand_starts = joints.index_select(-2, hand_indices[:, 0])
        hand_ends = joints.index_select(-2, hand_indices[:, 1])
        hand_midpoints.append((hand_starts + hand_ends) * 0.5)
    dense_hand = torch.cat(hand_midpoints, dim=-2)

    anchors = torch.cat((joints, body_midpoints, dense_hand), dim=-2)
    joint_radii = torch.full(
        (TOTAL_JOINT_COUNT,), radii.body_radius_m, device=joints.device, dtype=joints.dtype
    )
    joint_radii[BODY_JOINT_COUNT:] = radii.hand_radius_m

    torso_edge_mask = torch.tensor(
        [parent in TORSO_JOINTS or child in TORSO_JOINTS for parent, child in BODY_EDGES],
        device=joints.device,
        dtype=torch.bool,
    )
    body_midpoint_radii = torch.full(
        (len(BODY_EDGES),), radii.body_radius_m, device=joints.device, dtype=joints.dtype
    )
    body_midpoint_radii[torso_edge_mask] = radii.torso_radius_m
    hand_midpoint_radii = torch.full(
        (len(HAND_FINGER_EDGES) * 2,), radii.hand_radius_m, device=joints.device, dtype=joints.dtype
    )
    return anchors, torch.cat((joint_radii, body_midpoint_radii, hand_midpoint_radii))


def capsule_union_signed_distance(
    points: torch.Tensor,
    joints: torch.Tensor,
    radii: BodyProxyRadii,
) -> torch.Tensor:
    """Approximate signed distance to the body with a capsule union and hand spheres."""
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError(f"Expected points [B, T, N, 3], got {tuple(points.shape)}")
    if joints.shape[:2] != points.shape[:2] or joints.shape[-2:] != (TOTAL_JOINT_COUNT, 3):
        raise ValueError("Points and joints must share [B, T] with LIGHT's 52-joint layout")

    body_joints = joints[..., :BODY_JOINT_COUNT, :]
    parent = torch.tensor([edge[0] for edge in BODY_EDGES], device=points.device)
    child = torch.tensor([edge[1] for edge in BODY_EDGES], device=points.device)
    starts = body_joints.index_select(-2, parent)
    ends = body_joints.index_select(-2, child)
    segments = ends - starts
    point_offsets = points.unsqueeze(-2) - starts.unsqueeze(-3)
    segment_norm_sq = segments.square().sum(dim=-1).clamp_min(1e-8)
    projection = (point_offsets * segments.unsqueeze(-3)).sum(dim=-1) / segment_norm_sq.unsqueeze(-2)
    closest = starts.unsqueeze(-3) + projection.clamp(0.0, 1.0).unsqueeze(-1) * segments.unsqueeze(-3)

    torso_edge_mask = torch.tensor(
        [start in TORSO_JOINTS or end in TORSO_JOINTS for start, end in BODY_EDGES],
        device=points.device,
        dtype=torch.bool,
    )
    edge_radii = torch.full(
        (len(BODY_EDGES),), radii.body_radius_m, device=points.device, dtype=points.dtype
    )
    edge_radii[torso_edge_mask] = radii.torso_radius_m
    capsule_distance = torch.linalg.vector_norm(points.unsqueeze(-2) - closest, dim=-1) - edge_radii

    hand_joints = joints[..., BODY_JOINT_COUNT:, :]
    hand_distance = torch.cdist(points, hand_joints) - radii.hand_radius_m
    return torch.cat((capsule_distance, hand_distance), dim=-1).amin(dim=-1)
