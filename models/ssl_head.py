"""Masked-envelope reconstruction head for EMG encoder pretraining (v6 SSL).

Pretraining recipe:
  * Take a raw EMG window (B, C, T). Zero out ~15% of it in contiguous
    time spans (~40 ms each = one encoder token).
  * Encode → tokens (B, T', D) at ~50 Hz.
  * For each masked token position, predict the **per-channel log-RMS
    envelope** of the underlying 40 ms window of the *original*
    (unmasked) EMG. Envelope is the cheapest invariant that still forces
    the encoder to know what muscle activity occurred in each span —
    good proxy target for intent-relevant features.
  * Loss: MSE on masked positions only.

This gives the encoder a pretraining objective that (a) requires no
labels, and (b) aligns naturally with the downstream scalar-primary task
(both want to recover continuous envelope statistics from short EMG
windows). 25k unlabeled emg2pose sessions pretrain the encoder, then the
fine-tune trainer initializes from the resulting encoder state.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class MaskedEnvelopeHead(nn.Module):
    """Tokens → per-token per-channel log-RMS prediction."""

    def __init__(self, embed_dim: int, num_channels: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_channels),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T', D) → (B, T', C)."""
        return self.mlp(self.norm(tokens))


def compute_envelope_target(
    emg: torch.Tensor,
    samples_per_token: int,
    num_tokens: int,
) -> torch.Tensor:
    """Per-token per-channel log-RMS envelope of `emg`.

    Args:
        emg: (B, C, T) raw input EMG.
        samples_per_token: how many raw samples one encoder token covers.
            For the default stack this is 5 (stem) * 2^3 (TDS downsamples) = 40.
        num_tokens: target T' to match the encoder output length.

    Returns:
        (B, T', C) float tensor of log(RMS + 1e-6).
    """
    B, C, T = emg.shape
    usable = min(T, num_tokens * samples_per_token)
    trimmed = emg[..., :usable]
    actual_tokens = usable // samples_per_token
    trimmed = trimmed[..., :actual_tokens * samples_per_token]
    grouped = trimmed.reshape(B, C, actual_tokens, samples_per_token)
    rms = grouped.pow(2).mean(dim=-1).clamp_min(1e-10).sqrt()  # (B, C, actual_tokens)
    env = torch.log(rms + 1e-6).transpose(1, 2).contiguous()   # (B, actual_tokens, C)
    if actual_tokens < num_tokens:
        pad = env.new_zeros(B, num_tokens - actual_tokens, C)
        env = torch.cat([env, pad], dim=1)
    return env


def span_mask_emg(
    emg: torch.Tensor,
    mask_prob: float,
    span_samples: int,
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero out contiguous time spans in `emg`.

    For each sample in the batch, independently pick span starts with
    probability `mask_prob / span_samples` at each position so the
    expected fraction of masked samples is `mask_prob`.

    Args:
        emg: (B, C, T) raw EMG.
        mask_prob: target fraction of masked samples per example.
        span_samples: width of each contiguous masked span (in samples).

    Returns:
        masked_emg: (B, C, T) with masked spans replaced by zeros.
        sample_mask: (B, T) bool — True where the sample was masked.
    """
    B, C, T = emg.shape
    if span_samples <= 0:
        raise ValueError("span_samples must be positive")

    device = emg.device
    # Probability of starting a span at each position so that expected
    # coverage ≈ mask_prob. Guard against degenerate cases.
    start_prob = max(min(mask_prob / float(span_samples), 1.0), 0.0)
    rand = torch.rand(B, T, device=device, generator=generator)
    starts = rand < start_prob                                   # (B, T) bool
    # Dilate starts → span by 1D max-pool on the int view.
    kernel = torch.ones(1, 1, span_samples, device=device)
    span_mask = torch.nn.functional.conv1d(
        starts.float().unsqueeze(1), kernel, padding=span_samples - 1
    ).squeeze(1)
    span_mask = span_mask[..., :T] > 0.0                        # (B, T) bool
    masked_emg = emg.masked_fill(span_mask.unsqueeze(1), 0.0)
    return masked_emg, span_mask


def token_mask_from_sample_mask(
    sample_mask: torch.Tensor,
    samples_per_token: int,
    num_tokens: int,
) -> torch.Tensor:
    """Project a (B, T) sample-level mask onto the (B, T') token grid.

    A token is considered "masked" if ANY sample within its
    receptive-field window was masked.
    """
    B, T = sample_mask.shape
    usable = min(T, num_tokens * samples_per_token)
    trimmed = sample_mask[..., :usable]
    actual_tokens = usable // samples_per_token
    trimmed = trimmed[..., :actual_tokens * samples_per_token]
    grouped = trimmed.reshape(B, actual_tokens, samples_per_token)
    tok_mask = grouped.any(dim=-1)                               # (B, actual_tokens)
    if actual_tokens < num_tokens:
        pad = tok_mask.new_zeros(B, num_tokens - actual_tokens)
        tok_mask = torch.cat([tok_mask, pad], dim=1)
    return tok_mask


__all__ = [
    "MaskedEnvelopeHead",
    "compute_envelope_target",
    "span_mask_emg",
    "token_mask_from_sample_mask",
]
