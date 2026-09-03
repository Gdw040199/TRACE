# Adapted from https://github.com/wzyabcas/LIGHT/blob/62f43cd/common/quaternion.py
import torch
from torch.nn import functional as F


def rotation_6d_to_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    rotation_6d = rotation_6d.float()
    first, second = rotation_6d[..., :3], rotation_6d[..., 3:]
    basis_one = F.normalize(first, dim=-1, eps=1e-6)
    basis_two = second - (basis_one * second).sum(dim=-1, keepdim=True) * basis_one
    basis_two = F.normalize(basis_two, dim=-1, eps=1e-6)
    basis_three = torch.cross(basis_one, basis_two, dim=-1)
    return torch.stack((basis_one, basis_two, basis_three), dim=-2)
