"""TDS stem + Conformer seq-to-seq EMG encoder.

Architecture:
  stem:       Conv1d(C -> 64, k=5, s=5)              (2000Hz -> 400Hz)
  tds0..5:    TDS blocks with 3 stride-2 downsamples (400Hz -> 50Hz)
  conformer:  N Conformer blocks (MHSA + DW conv + FFN), N default 4
  proj:       Linear(tds_out -> embed_dim) + LayerNorm  (if tds_out != embed_dim)

The Conformer stack gives cross-token self-attention that the previous
BiLSTM lacked, which matters for sEMG since muscle-group coactivation
patterns need global context to disambiguate intent. TDS stem is kept
— it is a strong local spectro-temporal feature extractor — but the
BiLSTM is dropped in favor of attention.

`forward_features(emg)` returns `{"tokens": (B, T', embed_dim)}`. Downstream
heads consume the token sequence directly.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.conformer_block import ConformerBlock
from models.tds_block import TDSBlock


DEFAULT_TDS_CHANNELS = (64, 96, 128, 192, 256, 384)
DEFAULT_TDS_KERNELS = (15, 15, 13, 13, 11, 11)
DEFAULT_TDS_DOWNSAMPLE = (False, True, False, True, False, True)


class EMGEncoder(nn.Module):
    def __init__(
        self,
        num_channels: int = 16,
        embed_dim: int = 384,
        stem_kernel: int = 5,
        stem_stride: int = 5,
        tds_channels: Sequence[int] = DEFAULT_TDS_CHANNELS,
        tds_kernels: Sequence[int] = DEFAULT_TDS_KERNELS,
        tds_downsample: Sequence[bool] = DEFAULT_TDS_DOWNSAMPLE,
        dropout: float = 0.1,
        conformer_blocks: int = 4,
        conformer_heads: int = 6,
        conformer_conv_kernel: int = 31,
        conformer_ffn_expansion: int = 4,
        **kwargs,
    ):
        super().__init__()
        del kwargs  # tolerate unknown config keys during rollout

        tds_channels = [int(v) for v in tds_channels]
        tds_kernels = [int(v) for v in tds_kernels]
        tds_downsample = [bool(v) for v in tds_downsample]
        if not (len(tds_channels) == len(tds_kernels) == len(tds_downsample)):
            raise ValueError("tds_channels, tds_kernels, tds_downsample must have equal length")

        self.embed_dim = int(embed_dim)
        self.num_query_tokens = 0

        stem_out = tds_channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(
                num_channels, stem_out,
                kernel_size=stem_kernel, stride=stem_stride,
                padding=(stem_kernel - 1) // 2, bias=False,
            ),
            nn.BatchNorm1d(stem_out),
            nn.GELU(),
        )

        blocks: list[nn.Module] = []
        prev = stem_out
        for out_dim, k, ds in zip(tds_channels, tds_kernels, tds_downsample):
            blocks.append(
                TDSBlock(
                    in_dim=prev,
                    out_dim=out_dim,
                    kernel_size=k,
                    dropout=dropout,
                    downsample=ds,
                )
            )
            prev = out_dim
        self.tds_blocks = nn.ModuleList(blocks)
        self.tds_out_dim = prev

        # Project TDS output to the embed_dim the Conformer stack expects.
        if prev != self.embed_dim:
            self.tds_project = nn.Sequential(
                nn.Linear(prev, self.embed_dim),
                nn.LayerNorm(self.embed_dim),
            )
        else:
            self.tds_project = nn.Identity()

        self.conformer = nn.ModuleList([
            ConformerBlock(
                dim=self.embed_dim,
                num_heads=int(conformer_heads),
                ffn_expansion=int(conformer_ffn_expansion),
                conv_kernel=int(conformer_conv_kernel),
                dropout=float(dropout),
            )
            for _ in range(int(conformer_blocks))
        ])
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, emg: torch.Tensor) -> dict:
        """emg: (B, C, T) -> {"tokens": (B, T', embed_dim)}."""
        x = self.stem(emg)                    # (B, stem_out, T/stem_stride)
        x = x.transpose(1, 2)                 # (B, T1, stem_out)
        for block in self.tds_blocks:
            x = block(x)                      # (B, T', tds_out_dim)
        x = self.tds_project(x)               # (B, T', embed_dim)
        for block in self.conformer:
            x = block(x)
        return {"tokens": x}

    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        return self.forward_features(emg)["tokens"]

    def mean_pooled(self, emg: torch.Tensor) -> torch.Tensor:
        return self.forward_features(emg)["tokens"].mean(dim=1)
