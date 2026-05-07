"""Hierarchical metric-learning EMG intent model.

This is the default model for calibrated_context_v1:

    EMG clip -> encoder + envelope/time-domain branches -> window decoder
             -> context-state tracker over subwindows
             -> 24-D hierarchical state
             -> posture/activity/direction logits
             -> per-factor embeddings for prototype calibration

MOTION is composed hierarchically: hold is controlled by ACTIVITY=stable;
extend/flex are only active through the moving direction head.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.intent_hierarchy import (
    NUM_HIER_INTENT_TARGETS,
    compose_motion_logits,
    decode_hierarchical_factors,
    hier_state_to_intent_state_torch,
)
from data.label_generator import (
    NUM_FINGERS,
    NUM_INTENT_STATE_TARGETS,
    NUM_JOINTS,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from models.emg_encoder import EMGEncoder
from models.factor_heads import FactorQueryAttention
from models.finger_trajectory_head import FingerTrajectoryHead
from models.pose_decoder import PoseDecoder
from models.primitive_intent_model import EnvelopeBranch
from models.sequence_intent_model import PoseTeacherEncoder


class TimeDomainFeatureBranch(nn.Module):
    """Token-aligned time-domain EMG feature projection.

    Features are intentionally simple and cheap: mean absolute value, RMS,
    waveform length, and zero-crossing rate per channel.
    """

    def __init__(self, num_channels: int, embed_dim: int, samples_per_token: int = 40, dropout: float = 0.1):
        super().__init__()
        self.samples_per_token = max(int(samples_per_token), 1)
        self.num_channels = int(num_channels)
        in_dim = 4 * self.num_channels
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(embed_dim, embed_dim),
        )

    def _pool(self, x: torch.Tensor, target_tokens: int) -> torch.Tensor:
        feat = F.avg_pool1d(
            x,
            kernel_size=self.samples_per_token,
            stride=self.samples_per_token,
            ceil_mode=True,
        )
        if feat.shape[-1] != target_tokens:
            feat = F.interpolate(feat, size=target_tokens, mode="linear", align_corners=False)
        return feat

    def forward(self, emg: torch.Tensor, target_tokens: int) -> torch.Tensor:
        x = emg.float()
        mav = self._pool(x.abs(), target_tokens)
        rms = self._pool(x.pow(2), target_tokens).clamp_min(1e-8).sqrt()
        dx = x[..., 1:] - x[..., :-1]
        wl = self._pool(F.pad(dx.abs(), (1, 0)), target_tokens)
        zc = ((x[..., 1:] * x[..., :-1]) < 0).to(x.dtype)
        zc = self._pool(F.pad(zc, (1, 0)), target_tokens)
        feat = torch.cat([mav, rms, wl, zc], dim=1).transpose(1, 2).to(emg.dtype)
        return self.proj(feat)


class MultiScaleTokenConv(nn.Module):
    """Lightweight token-level multi-scale depthwise temporal conv block."""

    def __init__(self, embed_dim: int, kernels=(3, 7, 15), dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(embed_dim, embed_dim, kernel_size=int(k), padding=int(k) // 2, groups=embed_dim)
            for k in kernels
        ])
        self.pointwise = nn.Conv1d(embed_dim * len(self.branches), embed_dim, kernel_size=1)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = tokens.transpose(1, 2)
        y = torch.cat([branch(x) for branch in self.branches], dim=1)
        y = self.pointwise(y).transpose(1, 2)
        return self.norm(tokens + self.dropout(F.gelu(y)))


class HierarchicalIntentModel(nn.Module):
    """EMG clip -> hier_intent_v1 factors, state, and metric embeddings."""

    is_sequence_model = True

    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        enc_cfg = dict(model_cfg.get("encoder", {}))
        hier_cfg = dict(model_cfg.get("hierarchical_head", model_cfg.get("primitive_head", {})) or {})
        pose_cfg = dict(model_cfg.get("pose_decoder", {}) or {})
        finger_cfg = dict(model_cfg.get("finger_trajectory_head", {}) or {})

        num_channels = int(data_cfg.get("num_channels", 16))
        num_joints = int(data_cfg.get("num_joints", NUM_JOINTS))
        sample_rate = float(data_cfg.get("sample_rate", 2000))
        window_sec = float(data_cfg.get("subwindow_sec", data_cfg.get("window_sec", 1.0)))
        clip_sec = float(data_cfg.get("clip_sec", max(window_sec, 4.0)))
        stride_sec = float(data_cfg.get("subwindow_stride_sec", data_cfg.get("stride_sec", 0.5)))
        pose_target_hz = int(data_cfg.get("pose_target_hz", 30))
        embed_dim = int(enc_cfg.pop("embed_dim", 384))

        self.num_channels = num_channels
        self.num_joints = num_joints
        self.num_intent_state_targets = NUM_INTENT_STATE_TARGETS
        self.num_hier_intent_targets = NUM_HIER_INTENT_TARGETS
        self.num_scalar_targets = NUM_HIER_INTENT_TARGETS
        self.window_sec = window_sec
        self.clip_sec = clip_sec
        self.subwindow_stride_sec = stride_sec
        self.pose_target_hz = pose_target_hz
        self.pose_target_len = int(round(window_sec * pose_target_hz))
        self.clip_emg_len = int(round(clip_sec * sample_rate))
        self.embed_dim = embed_dim
        self.factor_keys = list(PROGRAM_KEYS)
        self.num_subwindows = int(round((clip_sec - window_sec) / max(stride_sec, 1e-6))) + 1
        self.num_subwindows = max(self.num_subwindows, 1)

        dropout = float(hier_cfg.get("dropout", 0.1))
        samples_per_token = int(hier_cfg.get("samples_per_token", 40))
        self.encoder = EMGEncoder(num_channels=num_channels, embed_dim=embed_dim, **enc_cfg)
        self.envelope = EnvelopeBranch(num_channels, embed_dim, samples_per_token=samples_per_token, dropout=dropout)
        self.time_features = TimeDomainFeatureBranch(
            num_channels, embed_dim, samples_per_token=samples_per_token, dropout=dropout
        )
        self.fuse_gate = nn.Sequential(nn.Linear(3 * embed_dim, embed_dim), nn.Sigmoid())
        self.fuse_norm = nn.LayerNorm(embed_dim)
        kernels = tuple(hier_cfg.get("multiscale_kernels", [3, 7, 15]))
        self.multiscale = nn.Sequential(*[
            MultiScaleTokenConv(embed_dim, kernels=kernels, dropout=dropout)
            for _ in range(max(int(hier_cfg.get("multiscale_blocks", 2)), 1))
        ])

        heads = int(hier_cfg.get("decoder_heads", 6))
        if embed_dim % heads != 0:
            heads = 1
        self.window_pos = nn.Parameter(torch.zeros(1, self.num_subwindows, embed_dim))
        self.local_pool = nn.Sequential(
            nn.LayerNorm(6 * embed_dim),
            nn.Linear(6 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.factor_attn = FactorQueryAttention(
            embed_dim=embed_dim,
            num_factors=len(PROGRAM_KEYS),
            num_heads=heads,
            dropout=dropout,
        )
        dec_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=int(hier_cfg.get("decoder_ffn_dim", 4 * embed_dim)),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.window_decoder = nn.TransformerEncoder(
            dec_layer,
            num_layers=max(int(hier_cfg.get("decoder_layers", 2)), 1),
            enable_nested_tensor=False,
        )
        state_layers = max(int(hier_cfg.get("state_tracker_layers", 1)), 1)
        state_bidir = bool(hier_cfg.get("state_tracker_bidirectional", True))
        state_hidden = embed_dim // 2 if state_bidir else embed_dim
        if state_bidir and state_hidden * 2 != embed_dim:
            state_bidir = False
            state_hidden = embed_dim
        self.context_state_tracker = nn.GRU(
            input_size=embed_dim,
            hidden_size=state_hidden,
            num_layers=state_layers,
            batch_first=True,
            bidirectional=state_bidir,
            dropout=float(hier_cfg.get("state_tracker_dropout", dropout)) if state_layers > 1 else 0.0,
        )
        self.context_state_fuse = nn.Sequential(
            nn.LayerNorm(2 * embed_dim),
            nn.Linear(2 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.context_state_norm = nn.LayerNorm(embed_dim)

        hidden = int(hier_cfg.get("hidden_dim", 512))
        self.state_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_HIER_INTENT_TARGETS),
        )
        self.state_embed = nn.Sequential(
            nn.LayerNorm(NUM_HIER_INTENT_TARGETS),
            nn.Linear(NUM_HIER_INTENT_TARGETS, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        cls_hidden = int(hier_cfg.get("classifier_hidden", 384))
        ctx_dim = 2 * embed_dim
        self.handshape_head = self._make_head(ctx_dim, cls_hidden, len(VOCAB["HANDSHAPE"]), dropout)
        self.fingers_head = self._make_head(ctx_dim, cls_hidden, len(VOCAB["FINGERS"]), dropout)
        self.activity_head = self._make_head(ctx_dim, cls_hidden, len(VOCAB["ACTIVITY"]), dropout)
        self.direction_head = self._make_head(ctx_dim, cls_hidden, 2, dropout)

        metric_dim = int(hier_cfg.get("metric_dim", 128))
        self.factor_embedding_heads = nn.ModuleDict({
            k: nn.Sequential(
                nn.LayerNorm(ctx_dim),
                nn.Linear(ctx_dim, cls_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(cls_hidden, metric_dim),
            )
            for k in PROGRAM_KEYS
        })

        self.pose_decoder = PoseDecoder(
            embed_dim=embed_dim,
            num_joints=num_joints,
            target_len=self.pose_target_len,
            hidden_dim=int(pose_cfg.get("hidden_dim", 256)),
            tcn_channels=int(pose_cfg.get("tcn_channels", 64)),
            tcn_blocks=int(pose_cfg.get("tcn_blocks", 2)),
            dropout=float(pose_cfg.get("dropout", dropout)),
        )
        self.finger_trajectory_head = FingerTrajectoryHead(
            embed_dim=embed_dim,
            num_fingers=NUM_FINGERS,
            target_len=self.pose_target_len,
            hidden_dim=int(finger_cfg.get("hidden_dim", 256)),
            tcn_channels=int(finger_cfg.get("tcn_channels", 96)),
            tcn_blocks=int(finger_cfg.get("tcn_blocks", 2)),
            dropout=float(finger_cfg.get("dropout", dropout)),
        )
        self.pose_teacher = PoseTeacherEncoder(
            embed_dim=embed_dim,
            num_joints=num_joints,
            num_fingers=NUM_FINGERS,
            dropout=float(hier_cfg.get("teacher_dropout", dropout)),
        )

    @staticmethod
    def _make_head(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def _build_subwindow_masks(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T, _ = tokens.shape
        centers = (torch.arange(T, device=tokens.device, dtype=torch.float32) + 0.5) / float(T)
        centers_sec = centers * float(self.clip_sec)
        masks = []
        for i in range(self.num_subwindows):
            start = i * self.subwindow_stride_sec
            end = start + self.window_sec
            m = (centers_sec >= start) & (centers_sec < end)
            if not bool(m.any()):
                nearest = torch.argmin((centers_sec - (start + 0.5 * self.window_sec)).abs())
                m = torch.zeros_like(m, dtype=torch.bool)
                m[nearest] = True
            masks.append(m.unsqueeze(0).expand(B, -1))
        return torch.stack(masks, dim=1).contiguous()

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _masked_std(tokens: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        m = mask.to(tokens.dtype).unsqueeze(-1)
        diff = (tokens - mean.unsqueeze(1)) * m
        var = (diff * diff).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return var.clamp(min=1e-8).sqrt()

    def _window_stats(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Subwindow-local first/mid/last/mean/delta/std statistics."""
        true_rank = torch.cumsum(mask.to(torch.long), dim=1) - 1
        true_count = mask.sum(dim=1, keepdim=True).clamp(min=1)
        third = torch.clamp(true_count // 3, min=1)
        two_third = torch.clamp((2 * true_count) // 3, min=2)
        first_mask = mask & (true_rank < third)
        mid_mask = mask & (true_rank >= third) & (true_rank < two_third)
        last_mask = mask & (true_rank >= two_third) & (true_rank < true_count)

        # Very short masks can leave the middle or last slice empty; fall back
        # to the full label-window mask so the pool remains finite.
        empty_mid = mid_mask.sum(dim=1) == 0
        empty_last = last_mask.sum(dim=1) == 0
        if bool(empty_mid.any()):
            mid_mask[empty_mid] = mask[empty_mid]
        if bool(empty_last.any()):
            last_mask[empty_last] = mask[empty_last]

        first = self._masked_mean(tokens, first_mask)
        middle = self._masked_mean(tokens, mid_mask)
        last = self._masked_mean(tokens, last_mask)
        level = self._masked_mean(tokens, mask)
        delta = last - first
        std = self._masked_std(tokens, mask, level)
        return torch.cat([first, middle, last, level, delta, std], dim=-1)

    def forward(
        self,
        emg: torch.Tensor,
        pose_targets: Optional[torch.Tensor] = None,
        finger_targets: Optional[torch.Tensor] = None,
        domain_grl_weight: float = 0.0,
    ) -> Dict[str, Any]:
        del domain_grl_weight
        enc = self.encoder.forward_features(emg)
        tokens = enc["tokens"]
        env_tokens = self.envelope(emg, target_tokens=tokens.shape[1])
        td_tokens = self.time_features(emg, target_tokens=tokens.shape[1])
        gate = self.fuse_gate(torch.cat([tokens, env_tokens, td_tokens], dim=-1))
        tokens = self.fuse_norm(tokens + gate * (env_tokens + td_tokens))
        tokens = self.multiscale(tokens)
        masks = self._build_subwindow_masks(tokens)

        local_tokens = []
        factor_tokens = []
        for i in range(self.num_subwindows):
            mask = masks[:, i, :]
            local_tokens.append(self.local_pool(self._window_stats(tokens, mask)))
            factor_tokens.append(self.factor_attn(tokens, mask))
        local_tokens_t = torch.stack(local_tokens, dim=1)
        factor_tokens_t = torch.stack(factor_tokens, dim=1)
        window_tokens = self.window_decoder(
            local_tokens_t + self.window_pos[:, :local_tokens_t.shape[1], :]
        )
        tracked_tokens, _ = self.context_state_tracker(window_tokens)
        window_tokens = self.context_state_norm(
            window_tokens + self.context_state_fuse(torch.cat([window_tokens, tracked_tokens], dim=-1))
        )

        intent_state_v3 = self.state_head(window_tokens)
        intent_state = hier_state_to_intent_state_torch(intent_state_v3)
        state_context = self.state_embed(intent_state_v3)
        factor_contexts = []
        for idx in range(len(PROGRAM_KEYS)):
            factor_contexts.append(
                torch.cat([factor_tokens_t[:, :, idx, :] + window_tokens, state_context], dim=-1)
            )
        factor_context = {key: factor_contexts[i] for i, key in enumerate(PROGRAM_KEYS)}

        handshape_logits = self.handshape_head(factor_context["HANDSHAPE"])
        fingers_logits = self.fingers_head(factor_context["FINGERS"])
        activity_logits = self.activity_head(factor_context["ACTIVITY"])
        direction_logits = self.direction_head(factor_context["MOTION"])
        motion_logits = compose_motion_logits(activity_logits, direction_logits)
        logits = {
            "HANDSHAPE": handshape_logits,
            "FINGERS": fingers_logits,
            "MOTION": motion_logits,
            "ACTIVITY": activity_logits,
        }
        factor_embeddings = {
            k: F.normalize(head(factor_context[k]), dim=-1)
            for k, head in self.factor_embedding_heads.items()
        }

        poses = []
        fingers = []
        for i in range(self.num_subwindows):
            mask = masks[:, i, :]
            poses.append(self.pose_decoder(tokens, mask))
            fingers.append(self.finger_trajectory_head(tokens, mask))

        out = {
            "tokens": tokens,
            "label_window_masks": masks,
            "emg_tokens": window_tokens,
            "local_tokens": local_tokens_t,
            "temporal_tokens": window_tokens,
            "context_state_tokens": tracked_tokens,
            "intent_state_v3": intent_state_v3,
            "hier_intent_state": intent_state_v3,
            "intent_state": intent_state,
            "logits": logits,
            "direction_logits": direction_logits,
            "factor_embeddings": factor_embeddings,
            "pose": torch.stack(poses, dim=1),
            "finger": torch.stack(fingers, dim=1),
        }
        if pose_targets is not None and finger_targets is not None:
            out["pose_tokens"] = self.pose_teacher(pose_targets, finger_targets)
        return out

    @torch.no_grad()
    def predict_factors(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        return {k: out["logits"][k].argmax(dim=-1) for k in self.factor_keys}

    @torch.no_grad()
    def predict_factors_from_intent_state(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        B, N, D = out["intent_state_v3"].shape
        state_np = out["intent_state_v3"].detach().float().cpu().numpy().reshape(B * N, D)
        decoded = decode_hierarchical_factors(state_np)
        return {
            k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["intent_state_v3"].device)
            for k in self.factor_keys
        }

    @torch.no_grad()
    def predict_factors_from_primitives(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.predict_factors_from_intent_state(emg)

    @torch.no_grad()
    def predict_factors_from_scalars(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.predict_factors_from_intent_state(emg)

    @torch.no_grad()
    def predict_factors_from_pose(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        from data.intent_hierarchy import hier_labeler_from_pose_batch

        out = self.forward(emg)
        B, N, J, T = out["pose"].shape
        pose_np = out["pose"].detach().float().cpu().numpy().reshape(B * N, J, T).transpose(0, 2, 1)
        decoded = hier_labeler_from_pose_batch(pose_np)
        return {k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["pose"].device) for k in self.factor_keys}

    @torch.no_grad()
    def predict_factors_from_fingers(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        from data.intent_hierarchy import hier_labeler_from_finger_trajectory_batch

        out = self.forward(emg)
        B, N, Fg, T = out["finger"].shape
        finger_np = out["finger"].detach().float().cpu().numpy().reshape(B * N, Fg, T).transpose(0, 2, 1)
        decoded = hier_labeler_from_finger_trajectory_batch(finger_np)
        return {k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["finger"].device) for k in self.factor_keys}

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def param_count(self) -> Dict[str, int]:
        def _count(module: Optional[nn.Module]) -> int:
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())

        head_params = (
            _count(self.envelope)
            + _count(self.time_features)
            + _count(self.fuse_gate)
            + _count(self.fuse_norm)
            + _count(self.multiscale)
            + self.window_pos.numel()
            + _count(self.local_pool)
            + _count(self.factor_attn)
            + _count(self.window_decoder)
            + _count(self.context_state_tracker)
            + _count(self.context_state_fuse)
            + _count(self.context_state_norm)
            + _count(self.state_head)
            + _count(self.state_embed)
            + _count(self.handshape_head)
            + _count(self.fingers_head)
            + _count(self.activity_head)
            + _count(self.direction_head)
            + _count(self.factor_embedding_heads)
        )
        return {
            "encoder": _count(self.encoder),
            "intent_head": head_params,
            "hierarchical_head": head_params,
            "pose_decoder": _count(self.pose_decoder),
            "finger_trajectory_head": _count(self.finger_trajectory_head),
            "pose_teacher": _count(self.pose_teacher),
            "temporal_decoder": _count(self.window_decoder),
            "domain_heads": 0,
            "total": _count(self),
        }
