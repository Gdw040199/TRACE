# Adapted from https://github.com/ai-lh/MotionHiFlow/blob/e0a1605/src/arch/vae/encdec.py

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(channels, maximum)
    while channels % groups:
        groups -= 1
    return groups


class ResidualTemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(self.dropout(F.silu(self.norm2(x))))
        return x + residual


class TemporalDownsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.skip = nn.Conv1d(channels, channels, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(F.pad(x, (0, x.shape[-1] % 2)))
        return self.conv(x) + residual


class TemporalUpsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        width: int,
        downsample_levels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(input_dim, width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [ResidualTemporalBlock(width, width, dropout) for _ in range(downsample_levels + 1)]
        )
        self.downsamples = nn.ModuleList([TemporalDownsample(width) for _ in range(downsample_levels)])
        self.to_stats = nn.Conv1d(width, latent_dim * 2, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(x)
        for index, downsample in enumerate(self.downsamples):
            x = self.blocks[index](x)
            x = downsample(x)
        stats = self.to_stats(self.blocks[-1](x))
        return stats.chunk(2, dim=1)


class TemporalDecoder(nn.Module):
    def __init__(
        self,
        output_dim: int,
        latent_dim: int,
        width: int,
        downsample_levels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(latent_dim, width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [ResidualTemporalBlock(width, width, dropout) for _ in range(downsample_levels + 1)]
        )
        self.upsamples = nn.ModuleList([TemporalUpsample(width) for _ in range(downsample_levels)])
        self.output_proj = nn.Conv1d(width, output_dim, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, target_length: int) -> torch.Tensor:
        x = self.input_proj(z)
        for index, upsample in enumerate(self.upsamples):
            x = upsample(self.blocks[index](x))
        x = self.blocks[-1](x)
        x = F.interpolate(x, size=target_length, mode="linear", align_corners=False)
        return self.output_proj(x)


def latent_lengths(lengths: torch.Tensor, downsample_levels: int) -> torch.Tensor:
    factor = 2 ** downsample_levels
    return torch.div(lengths + factor - 1, factor, rounding_mode="floor")


def temporal_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    steps = torch.arange(max_length, device=lengths.device)
    return steps.unsqueeze(0) < lengths.unsqueeze(1)
