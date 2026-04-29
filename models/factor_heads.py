"""robust_v1 factor head: hard-boundary classifiers + intent-state regressor.

Why this shape:
  * v5's shared-MLP classifier plateaued at F1=0.52 on hard labels.
  * v6's pure-regression head plateaued on the *same* representation
    because Huber on scalars is not F1-aligned — a scalar prediction on
    the wrong side of a labeler threshold costs no more than one on the
    right side.
  * v6.5 brought classification back with three structural fixes:
      (1) soft-target CE (temperature-softmax around thresholds) — gives
          the model a smooth, F1-aligned objective that still agrees with
          the hard labeler at its peak.
      (2) per-factor cross-attention — one learned query per factor
          attends over label-window tokens only, so each classifier gets
          a pooled representation specialized to its physics (level for
          HANDSHAPE/FINGERS, endpoint change for MOTION/ACTIVITY).
      (3) aux Huber on robust intent state — cotraining signal that forces the
          encoder to preserve continuous pose features, which is exactly
          what the classifiers need. Kept as a co-objective, not the
          primary one.

  * The second v7 rewrite adds an explicit temporal-dynamics path. The
    plateaued real run improved reconstruction losses while MOTION/HANDSHAPE
    F1 stayed flat, which means the classifier needs direct start/end/change
    features instead of hoping pooled attention will rediscover them.

Head outputs per forward call:
    {
      "logits":  {factor_key: (B, num_classes)}    # per-factor classifiers
      "intent_state": (B, NUM_INTENT_STATE_TARGETS) # aux regression path
    }
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.label_generator import NUM_INTENT_STATE_TARGETS
from data.vocab import PROGRAM_KEYS, VOCAB


# ---------------------------------------------------------------- pooling utils


def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """tokens (B, T, D), mask (B, T) bool → (B, D) mean over True positions."""
    m = mask.to(tokens.dtype).unsqueeze(-1)
    s = (tokens * m).sum(dim=1)
    denom = m.sum(dim=1).clamp(min=1.0)
    return s / denom


def _masked_std(tokens: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    m = mask.to(tokens.dtype).unsqueeze(-1)
    diff = (tokens - mean.unsqueeze(1)) * m
    var = (diff * diff).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    return var.clamp(min=1e-8).sqrt()


def _delta_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """second-half mean − first-half mean over True tokens — a temporal Δ."""
    true_cumsum = torch.cumsum(mask.to(torch.long), dim=1) - 1
    true_count = mask.sum(dim=1, keepdim=True).clamp(min=1)
    half = true_count // 2
    first_mask = mask & (true_cumsum < half)
    second_mask = mask & (true_cumsum >= half) & (true_cumsum < true_count)
    degenerate = (half <= 0).squeeze(-1)
    if degenerate.any():
        first_mask[degenerate] = mask[degenerate]
        second_mask[degenerate] = mask[degenerate]
    return _masked_mean(tokens, second_mask) - _masked_mean(tokens, first_mask)


class MultiViewPool(nn.Module):
    """level ⊕ delta ⊕ std over masked tokens → (B, 3D). Used by the aux head."""

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        level = _masked_mean(tokens, mask)
        delta = _delta_pool(tokens, mask)
        std = _masked_std(tokens, mask, level)
        return torch.cat([level, delta, std], dim=-1)


class TemporalDynamicsPool(nn.Module):
    """Start/mid/end/change statistics over the label window.

    Attention pooling is expressive, but MOTION and ACTIVITY are endpoint
    decisions. This pool gives every factor classifier a direct view of where
    the token trajectory starts, where it ends, and how much it moves inside
    the label window.
    """

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.depthwise = nn.Conv1d(
            self.embed_dim, self.embed_dim, kernel_size=5, padding=2,
            groups=self.embed_dim,
        )
        self.pointwise = nn.Conv1d(self.embed_dim, self.embed_dim, kernel_size=1)
        self.drop = nn.Dropout(float(dropout))

    @staticmethod
    def _select_label_window(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        idx = torch.nonzero(mask[0], as_tuple=False).flatten()
        if idx.numel() == 0:
            return tokens
        return tokens[:, int(idx[0].item()): int(idx[-1].item()) + 1, :]

    @staticmethod
    def _chunk_mean(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
        T = max(int(x.shape[1]), 1)
        start = min(max(int(start), 0), T - 1)
        end = min(max(int(end), start + 1), T)
        return x[:, start:end, :].mean(dim=1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self._select_label_window(tokens, mask)
        x = self.norm(x)
        y = x.transpose(1, 2)
        y = self.pointwise(F.gelu(self.depthwise(y))).transpose(1, 2)
        x = x + self.drop(y)

        T = max(int(x.shape[1]), 1)
        a = max(T // 3, 1)
        b = max((2 * T) // 3, a + 1)
        first = self._chunk_mean(x, 0, a)
        middle = self._chunk_mean(x, a, min(b, T))
        last = self._chunk_mean(x, min(b, T - 1), T)
        level = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False) if T > 1 else torch.zeros_like(level)
        delta = last - first
        if T > 1:
            step = x[:, 1:, :] - x[:, :-1, :]
            signed_step = step.mean(dim=1)
            abs_step = step.abs().mean(dim=1)
        else:
            signed_step = torch.zeros_like(level)
            abs_step = torch.zeros_like(level)
        return torch.cat(
            [first, middle, last, level, delta, signed_step, abs_step, std],
            dim=-1,
        )


# -------------------------------------------------------- per-factor attention


class FactorQueryAttention(nn.Module):
    """One learned query per factor, multi-head attention over label-window tokens.

    Each factor's query acts as a gather operator that pulls out whichever
    tokens are discriminative for that factor. Context tokens outside the
    label window are masked out entirely (attention weight driven to 0).
    """

    def __init__(self, embed_dim: int, num_factors: int = 4, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
        self.embed_dim = embed_dim
        self.num_factors = num_factors
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Learned per-factor queries (F, D); broadcast over batch.
        self.queries = nn.Parameter(torch.randn(num_factors, embed_dim) * 0.02)
        self.kv_norm = nn.LayerNorm(embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """tokens (B, T, D), mask (B, T) bool → (B, F, D) pooled per-factor."""
        B, T, D = tokens.shape
        H, Dh = self.num_heads, self.head_dim

        t_n = self.kv_norm(tokens)
        k = self.k_proj(t_n).view(B, T, H, Dh).transpose(1, 2)     # (B, H, T, Dh)
        v = self.v_proj(t_n).view(B, T, H, Dh).transpose(1, 2)     # (B, H, T, Dh)
        # Shared query per-head across the batch.
        q = self.queries.view(self.num_factors, H, Dh)             # (F, H, Dh)
        q = q.unsqueeze(0).expand(B, -1, -1, -1).transpose(1, 2)   # (B, H, F, Dh)

        scores = torch.einsum("bhfd,bhtd->bhft", q, k) * self.scale  # (B, H, F, T)
        # Mask out non-label-window tokens before softmax.
        mask_exp = mask.view(B, 1, 1, T)  # (B, 1, 1, T)
        scores = scores.masked_fill(~mask_exp, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        pooled = torch.einsum("bhft,bhtd->bhfd", attn, v)           # (B, H, F, Dh)
        pooled = pooled.transpose(1, 2).contiguous().view(B, self.num_factors, D)
        return self.out_proj(pooled)


# --------------------------------------------------------------------- classifier


class FactorClassifier(nn.Module):
    """LN -> configurable MLP(D -> hidden -> K) single-factor classifier."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        num_layers: int = 1,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        layers: List[nn.Module] = []
        prev = int(embed_dim)
        for _ in range(max(int(num_layers), 1)):
            layers.append(nn.Linear(prev, int(hidden_dim)))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(float(dropout)))
            prev = int(hidden_dim)
        layers.append(nn.Linear(prev, int(num_classes)))
        self.mlp = nn.Sequential(*layers)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(pooled))


# -------------------------------------------------------------------- intent head


class IntentHead(nn.Module):
    """Per-factor classifiers + aux 13-D robust intent-state regressor.

    Forward returns:
        {
          "logits":  Dict[factor_key, (B, num_classes)]
          "intent_state": (B, NUM_INTENT_STATE_TARGETS)
        }

    The classifier path is the primary inference path; the scalar path is
    co-supervision that backpropagates into the encoder.
    """

    FACTOR_CLASS_COUNTS: Tuple[int, ...] = tuple(len(VOCAB[k]) for k in PROGRAM_KEYS)

    def __init__(
        self,
        embed_dim: int,
        classifier_hidden: int = 256,
        scalar_hidden: int = 512,
        scalar_num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_scalar_targets: int = NUM_INTENT_STATE_TARGETS,
        use_dynamics: bool = False,
        classifier_layers: int = 1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_factors = len(PROGRAM_KEYS)
        self.num_scalar_targets = int(num_scalar_targets)
        self.use_dynamics = bool(use_dynamics)

        self.factor_attn = FactorQueryAttention(
            embed_dim=self.embed_dim,
            num_factors=self.num_factors,
            num_heads=int(num_heads),
            dropout=float(dropout),
        )
        self.factor_classifiers = nn.ModuleList([
            FactorClassifier(
                embed_dim=self.embed_dim,
                num_classes=int(k),
                hidden_dim=int(classifier_hidden),
                dropout=float(dropout),
                num_layers=int(classifier_layers),
            )
            for k in self.FACTOR_CLASS_COUNTS
        ])

        # Aux state path: multi-view pool → MLP → robust_v1 intent state.
        self.aux_pool = MultiViewPool()
        aux_in = 3 * self.embed_dim
        self.aux_norm = nn.LayerNorm(aux_in)
        self.stats_proj = nn.Sequential(
            nn.Linear(aux_in, self.embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        if self.use_dynamics:
            dyn_in = 8 * self.embed_dim
            self.dynamics_pool = TemporalDynamicsPool(self.embed_dim, dropout=float(dropout))
            self.dynamics_proj = nn.Sequential(
                nn.LayerNorm(dyn_in),
                nn.Linear(dyn_in, self.num_factors * self.embed_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
        else:
            self.dynamics_pool = None
            self.dynamics_proj = None
        layers: List[nn.Module] = []
        prev = aux_in
        for _ in range(max(int(scalar_num_layers) - 1, 1)):
            layers.append(nn.Linear(prev, int(scalar_hidden)))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(float(dropout)))
            prev = int(scalar_hidden)
        layers.append(nn.Linear(prev, self.num_scalar_targets))
        self.aux_mlp = nn.Sequential(*layers)
        self.scalar_to_factor = nn.Sequential(
            nn.LayerNorm(self.num_scalar_targets),
            nn.Linear(self.num_scalar_targets, self.num_factors * self.embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled = self.factor_attn(tokens, mask)  # (B, F, D)
        aux_view = self.aux_norm(self.aux_pool(tokens, mask))
        aux = self.aux_mlp(aux_view)
        stats_context = self.stats_proj(aux_view).unsqueeze(1)
        scalar_context = self.scalar_to_factor(aux).view(
            aux.shape[0], self.num_factors, self.embed_dim
        )
        pooled = pooled + stats_context + scalar_context
        if self.dynamics_pool is not None and self.dynamics_proj is not None:
            dynamics_context = self.dynamics_proj(self.dynamics_pool(tokens, mask)).view(
                aux.shape[0], self.num_factors, self.embed_dim
            )
            pooled = pooled + dynamics_context
        logits: Dict[str, torch.Tensor] = {}
        for i, key in enumerate(PROGRAM_KEYS):
            logits[key] = self.factor_classifiers[i](pooled[:, i, :])
        return {"logits": logits, "intent_state": aux}


__all__ = [
    "MultiViewPool",
    "TemporalDynamicsPool",
    "FactorQueryAttention",
    "FactorClassifier",
    "IntentHead",
]
