"""Time-Depth Separable (TDS) convolution block used by the EMG encoder.

Reference: Meta's vemg2pose (NeurIPS 2024) uses stacked TDS blocks to turn
raw sEMG into a pose-regressive feature sequence. A block separates the
temporal convolution (depthwise, per-channel) from channel mixing
(pointwise 1x1), with a pre-norm residual at each step and an optional
stride-2 downsample and/or channel expansion at the block boundary.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TDSBlock(nn.Module):
    """One TDS block with optional channel expansion and temporal downsample.

    Input:  (B, T, in_dim)
    Output: (B, T // (2 if downsample else 1), out_dim)
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        kernel_size: int = 15,
        dropout: float = 0.1,
        downsample: bool = False,
    ):
        super().__init__()
        out_dim = int(out_dim or in_dim)
        self.in_dim = int(in_dim)
        self.out_dim = out_dim
        self.downsample = bool(downsample)

        if in_dim != out_dim:
            self.project = nn.Conv1d(in_dim, out_dim, kernel_size=1, bias=False)
        else:
            self.project = nn.Identity()

        padding = (kernel_size - 1) // 2
        self.temporal_conv = nn.Conv1d(
            out_dim, out_dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=out_dim,
            bias=False,
        )
        self.channel_mix = nn.Sequential(
            nn.Conv1d(out_dim, out_dim * 2, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv1d(out_dim * 2, out_dim, kernel_size=1, bias=False),
        )

        self.norm1 = nn.LayerNorm(out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, in_dim) -> (B, T', out_dim)."""
        # Channel expansion (pointwise) if in_dim != out_dim.
        xt = x.transpose(1, 2)
        xt = self.project(xt)
        x = xt.transpose(1, 2)

        # Depthwise temporal conv, pre-norm residual.
        residual = x
        y = self.norm1(x).transpose(1, 2)
        y = self.temporal_conv(y)
        y = F.gelu(y)
        y = self.drop(y).transpose(1, 2)
        x = residual + y

        # Pointwise channel mixing, pre-norm residual.
        residual = x
        y = self.norm2(x).transpose(1, 2)
        y = self.channel_mix(y)
        y = self.drop(y).transpose(1, 2)
        x = residual + y

        if self.downsample:
            x = F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)

        return x
