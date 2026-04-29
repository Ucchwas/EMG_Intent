"""Label-aligned finger-flexion trajectory decoder.

The intent labeler only needs five normalized finger-flexion trajectories:
median flexion for posture/finger factors and robust endpoint deltas for
MOTION/ACTIVITY. Predicting this compact trajectory gives the encoder dense
temporal supervision without letting full 20-joint pose loss dominate the
classification objective.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.norm2 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv1(self.norm1(x)))
        y = self.drop(y)
        y = self.conv2(self.norm2(y))
        return x + y


class FingerTrajectoryHead(nn.Module):
    """Encoder tokens -> normalized finger flexion, shape (B, 5, T_target)."""

    def __init__(
        self,
        embed_dim: int,
        num_fingers: int = 5,
        target_len: int = 30,
        hidden_dim: int = 256,
        tcn_channels: int = 96,
        tcn_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_fingers = int(num_fingers)
        self.target_len = int(target_len)
        self.token_norm = nn.LayerNorm(self.embed_dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.num_fingers),
        )
        self.tcn_in = nn.Conv1d(self.num_fingers, int(tcn_channels), kernel_size=1)
        self.tcn = nn.Sequential(*[
            _ResidualTCNBlock(int(tcn_channels), kernel_size=5, dropout=float(dropout))
            for _ in range(max(int(tcn_blocks), 1))
        ])
        self.tcn_out = nn.Conv1d(int(tcn_channels), self.num_fingers, kernel_size=1)

    def _select_label_window(self, tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return tokens
        idx = torch.nonzero(mask[0], as_tuple=False).flatten()
        if idx.numel() == 0:
            return tokens
        return tokens[:, int(idx[0].item()): int(idx[-1].item()) + 1, :]

    def forward(self, tokens: torch.Tensor, label_window_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._select_label_window(tokens, label_window_mask)
        x = self.token_mlp(self.token_norm(x)).transpose(1, 2)
        if x.shape[-1] != self.target_len:
            x = F.interpolate(x, size=self.target_len, mode="linear", align_corners=False)
        x = self.tcn_in(x)
        x = self.tcn(x)
        x = self.tcn_out(x)
        return torch.sigmoid(x)


__all__ = ["FingerTrajectoryHead"]
