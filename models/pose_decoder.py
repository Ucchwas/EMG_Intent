"""v7 pose decoder: encoder tokens → normalized (B, 20, T_target) pose trajectory.

Why v7 brings back a pose decoder (v5 had one that collapsed, v6/v6.5 deleted it):

  Real v6.5 training on emg2pose shows the encoder is fine at envelope /
  amplitude features (mean_flex MAE ~0.10) but fails at temporal
  derivatives (mean_abs_speed MAE 0.34 vs 0.15 threshold, slope MAE 0.13
  vs 0.08 threshold). The MultiViewPool's "delta" and "std" summaries
  are not derivative estimators. Without a per-timestep supervised
  output, the Conformer tokens carry a mean-pooled dynamics signal that
  cross-entropy on 10 class logits cannot sharpen.

  Predicting pose(t) directly supplies 20 × T_target dense continuous
  targets per window. Temporal derivatives fall out of the predicted
  trajectory for free, and explicit velocity loss prevents the v5
  failure mode where the decoder learned mean-pose and predicted zero
  velocity. This is the standard emg2pose baseline approach.

Design:
  - Input:  encoder tokens (B, T_enc, D) at ~50 Hz (2000 Hz / (5*2^3)).
  - Output: pose (B, 20, T_target) in normalized [0, 1] space, at 30 Hz.
  - Pipeline: LayerNorm → per-token MLP to 20 joints → temporal
    interpolation to T_target → 1D TCN refinement (two residual blocks).

The pose output is sigmoid-activated because ground truth is normalized
to [0, 1] by session (p5, p95); Huber in normalized space is the loss.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TCNBlock(nn.Module):
    """Causal 1D conv refinement block; residual, pre-GroupNorm."""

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


class PoseDecoder(nn.Module):
    """Encoder tokens → (B, num_joints, T_target) normalized pose.

    Args:
      embed_dim: encoder token dim (D).
      num_joints: output pose dim (20 for emg2pose).
      target_len: output time length (pose_target_hz * window_sec).
      hidden_dim: per-token MLP hidden dim.
      tcn_channels: TCN refinement channel count.
      tcn_blocks: number of TCN residual blocks.
      dropout: dropout rate.
    """

    def __init__(
        self,
        embed_dim: int,
        num_joints: int = 20,
        target_len: int = 30,
        hidden_dim: int = 256,
        tcn_channels: int = 64,
        tcn_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_joints = int(num_joints)
        self.target_len = int(target_len)

        self.token_norm = nn.LayerNorm(self.embed_dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_joints),
        )

        self.tcn_in = nn.Conv1d(self.num_joints, tcn_channels, kernel_size=1)
        self.tcn = nn.Sequential(*[
            _TCNBlock(tcn_channels, kernel_size=5, dropout=dropout)
            for _ in range(max(int(tcn_blocks), 1))
        ])
        self.tcn_out = nn.Conv1d(tcn_channels, self.num_joints, kernel_size=1)

    def _select_label_window(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Restrict to the label-window tokens (same slice across the batch).

        The dataset builds a label-window mask whose True region is
        contiguous AND identical across batch elements (driven purely by
        context_before_sec / window_sec / total). So a single slice is
        sufficient and keeps the op TorchScript-friendly.
        """
        if mask is None:
            return tokens
        m = mask[0]  # (T_enc,)
        idx = torch.nonzero(m, as_tuple=False).flatten()
        if idx.numel() == 0:
            return tokens
        start = int(idx[0].item())
        end = int(idx[-1].item()) + 1
        return tokens[:, start:end, :]

    def forward(
        self,
        tokens: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """tokens (B, T_enc, D), mask (B, T_enc) bool → pose (B, 20, T_target)."""
        x = self._select_label_window(tokens, label_window_mask)   # (B, T_lbl, D)
        x = self.token_mlp(self.token_norm(x))                     # (B, T_lbl, 20)
        x = x.transpose(1, 2)                                      # (B, 20, T_lbl)
        # Resample to T_target along time.
        if x.shape[-1] != self.target_len:
            x = F.interpolate(x, size=self.target_len, mode="linear", align_corners=False)
        # TCN refinement for local temporal smoothing & derivative signal.
        x = self.tcn_in(x)
        x = self.tcn(x)
        x = self.tcn_out(x)
        # Sigmoid: ground-truth pose is normalized to [0, 1] per session.
        return torch.sigmoid(x)


__all__ = ["PoseDecoder"]
