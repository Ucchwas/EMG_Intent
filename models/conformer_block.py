"""Conformer block — multi-head self-attention + depthwise conv + FFN.

Standard Conformer macro-layer (Gulati et al., 2020):
    x -> x + 0.5 * FFN1(x)            (half-step residual)
    x -> x + MHSA(x)
    x -> x + ConvModule(x)            (depthwise temporal conv)
    x -> x + 0.5 * FFN2(x)            (half-step residual)
    x -> LayerNorm(x)

Pre-norm inside each sub-module. Self-attention uses rotary position
embedding so the block is translation-equivariant along time and supports
arbitrary context lengths without re-training positional tables.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rope_cache(seq_len: int, head_dim: int, device, dtype=torch.float32):
    """Compute rotary position embedding sin/cos tables for this call."""
    half = head_dim // 2
    freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    t = torch.arange(seq_len, device=device, dtype=dtype)
    ang = torch.einsum("t,d->td", t, freq)   # (T, half)
    return ang.sin(), ang.cos()


def _apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D) — rotate pairs along D."""
    d = x.shape[-1]
    half = d // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot1 = x1 * cos[None, None, :, :] - x2 * sin[None, None, :, :]
    rot2 = x1 * sin[None, None, :, :] + x2 * cos[None, None, :, :]
    return torch.cat([rot1, rot2], dim=-1)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]
        sin, cos = _rope_cache(T, self.head_dim, x.device, x.dtype)
        q = _apply_rope(q, sin, cos)
        k = _apply_rope(k, sin, cos)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0,
        )  # (B, H, T, Dh)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.out(y)


class ConvModule(nn.Module):
    """Conformer conv module: pointwise-glu → depthwise conv → BN → swish → pointwise."""

    def __init__(self, dim: int, kernel_size: int = 31, dropout: float = 0.0):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.norm = nn.LayerNorm(dim)
        self.pointwise1 = nn.Conv1d(dim, 2 * dim, 1, bias=True)
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, groups=dim, bias=True,
        )
        self.bn = nn.BatchNorm1d(dim)
        self.pointwise2 = nn.Conv1d(dim, dim, 1, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        y = self.norm(x).transpose(1, 2)       # (B, D, T)
        y = self.pointwise1(y)                 # (B, 2D, T)
        y = F.glu(y, dim=1)                    # (B, D, T)
        y = self.depthwise(y)
        y = self.bn(y)
        y = F.silu(y)
        y = self.pointwise2(y)
        y = self.drop(y)
        return y.transpose(1, 2)               # (B, T, D)


class FeedForward(nn.Module):
    def __init__(self, dim: int, expansion: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, expansion * dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int = 384,
        num_heads: int = 6,
        ffn_expansion: int = 4,
        conv_kernel: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = FeedForward(dim, ffn_expansion, dropout)
        self.mhsa_norm = nn.LayerNorm(dim)
        self.mhsa = MultiHeadSelfAttention(dim, num_heads, dropout)
        self.mhsa_drop = nn.Dropout(dropout)
        self.conv = ConvModule(dim, conv_kernel, dropout)
        self.ffn2 = FeedForward(dim, ffn_expansion, dropout)
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa_drop(self.mhsa(self.mhsa_norm(x)))
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)
