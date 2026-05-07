"""Primitive-first EMG intent model.

This is the default model for the calibrated primitive intent redesign:

    EMG clip -> encoder tokens + envelope tokens -> window-query decoder
             -> primitive_v2 state + uncertainty -> factor logits

The factor classifiers are intentionally conditioned on predicted primitives.
That makes the symbolic outputs depend on a smooth, pose-grounded bottleneck
instead of forcing the encoder to learn thresholded labels directly.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.intent_primitives import (
    NUM_PRIMITIVE_TARGETS,
    decode_factors_from_primitives,
    primitive_to_intent_state_torch,
)
from data.label_generator import (
    NUM_FINGERS,
    NUM_INTENT_STATE_TARGETS,
    NUM_JOINTS,
    labeler_from_finger_trajectory_batch,
    labeler_from_pose_batch,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from models.emg_encoder import EMGEncoder
from models.finger_trajectory_head import FingerTrajectoryHead
from models.pose_decoder import PoseDecoder


class EnvelopeBranch(nn.Module):
    """Token-aligned log-RMS EMG envelope projection."""

    def __init__(self, num_channels: int, embed_dim: int, samples_per_token: int = 40, dropout: float = 0.1):
        super().__init__()
        self.samples_per_token = max(int(samples_per_token), 1)
        self.proj = nn.Sequential(
            nn.LayerNorm(int(num_channels)),
            nn.Linear(int(num_channels), int(embed_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(embed_dim), int(embed_dim)),
        )

    def forward(self, emg: torch.Tensor, target_tokens: int) -> torch.Tensor:
        # emg: (B, C, T). Pool power envelope to token cadence.
        power = emg.float().pow(2)
        env = F.avg_pool1d(
            power,
            kernel_size=self.samples_per_token,
            stride=self.samples_per_token,
            ceil_mode=True,
        ).clamp_min(1e-8).sqrt().log1p()
        if env.shape[-1] != target_tokens:
            env = F.interpolate(env, size=target_tokens, mode="linear", align_corners=False)
        return self.proj(env.transpose(1, 2).to(emg.dtype))


class PrimitiveEMGIntentModel(nn.Module):
    """EMG clip -> primitive_v2 + robust intent factors."""

    is_sequence_model = True

    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        enc_cfg = dict(model_cfg.get("encoder", {}))
        prim_cfg = dict(model_cfg.get("primitive_head", {}) or {})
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
        self.num_primitive_targets = NUM_PRIMITIVE_TARGETS
        self.num_scalar_targets = NUM_PRIMITIVE_TARGETS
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

        self.encoder = EMGEncoder(num_channels=num_channels, embed_dim=embed_dim, **enc_cfg)
        self.envelope = EnvelopeBranch(
            num_channels=num_channels,
            embed_dim=embed_dim,
            samples_per_token=int(prim_cfg.get("samples_per_token", 40)),
            dropout=float(prim_cfg.get("dropout", 0.1)),
        )
        self.fuse_norm = nn.LayerNorm(embed_dim)
        self.fuse_gate = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.Sigmoid(),
        )

        heads = int(prim_cfg.get("decoder_heads", 6))
        if embed_dim % heads != 0:
            heads = 1
        self.window_queries = nn.Parameter(torch.randn(1, self.num_subwindows, embed_dim) * 0.02)
        self.query_attn = nn.MultiheadAttention(embed_dim, heads, dropout=float(prim_cfg.get("dropout", 0.1)), batch_first=True)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=int(prim_cfg.get("decoder_ffn_dim", 4 * embed_dim)),
            dropout=float(prim_cfg.get("dropout", 0.1)),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.window_decoder = nn.TransformerEncoder(
            dec_layer,
            num_layers=max(int(prim_cfg.get("decoder_layers", 2)), 1),
            enable_nested_tensor=False,
        )

        hidden = int(prim_cfg.get("hidden_dim", 512))
        dropout = float(prim_cfg.get("dropout", 0.1))
        self.primitive_mean = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_PRIMITIVE_TARGETS),
        )
        self.primitive_logvar = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, NUM_PRIMITIVE_TARGETS),
        )
        self.primitive_embed = nn.Sequential(
            nn.LayerNorm(NUM_PRIMITIVE_TARGETS),
            nn.Linear(NUM_PRIMITIVE_TARGETS, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.factor_heads = nn.ModuleDict({
            k: nn.Sequential(
                nn.LayerNorm(2 * embed_dim),
                nn.Linear(2 * embed_dim, int(prim_cfg.get("classifier_hidden", 384))),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(prim_cfg.get("classifier_hidden", 384)), len(VOCAB[k])),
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
            dropout=float(pose_cfg.get("dropout", 0.1)),
        )
        self.finger_trajectory_head = FingerTrajectoryHead(
            embed_dim=embed_dim,
            num_fingers=NUM_FINGERS,
            target_len=self.pose_target_len,
            hidden_dim=int(finger_cfg.get("hidden_dim", 256)),
            tcn_channels=int(finger_cfg.get("tcn_channels", 96)),
            tcn_blocks=int(finger_cfg.get("tcn_blocks", 2)),
            dropout=float(finger_cfg.get("dropout", 0.1)),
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

    def forward(
        self,
        emg: torch.Tensor,
        pose_targets: Optional[torch.Tensor] = None,
        finger_targets: Optional[torch.Tensor] = None,
        domain_grl_weight: float = 0.0,
    ) -> Dict[str, Any]:
        del pose_targets, finger_targets, domain_grl_weight
        enc = self.encoder.forward_features(emg)
        tokens = enc["tokens"]
        env_tokens = self.envelope(emg, target_tokens=tokens.shape[1])
        gate = self.fuse_gate(torch.cat([tokens, env_tokens], dim=-1))
        tokens = self.fuse_norm(tokens + gate * env_tokens)
        masks = self._build_subwindow_masks(tokens)

        queries = self.window_queries.expand(tokens.shape[0], -1, -1)
        window_tokens, _ = self.query_attn(queries, tokens, tokens)
        window_tokens = self.window_decoder(window_tokens)

        primitive = self.primitive_mean(window_tokens)
        # Clamp log variance for stable NLL; mean remains unconstrained so
        # calibrated scale/bias can correct domain shifts.
        primitive_logvar = self.primitive_logvar(window_tokens).clamp(-6.0, 3.0)
        intent_state = primitive_to_intent_state_torch(primitive)
        prim_context = self.primitive_embed(primitive)
        cls_context = torch.cat([window_tokens, prim_context], dim=-1)
        logits = {k: self.factor_heads[k](cls_context) for k in PROGRAM_KEYS}

        poses = []
        fingers = []
        for i in range(self.num_subwindows):
            mask = masks[:, i, :]
            poses.append(self.pose_decoder(tokens, mask))
            fingers.append(self.finger_trajectory_head(tokens, mask))

        return {
            "tokens": tokens,
            "label_window_masks": masks,
            "emg_tokens": window_tokens,
            "temporal_tokens": window_tokens,
            "primitive_state": primitive,
            "primitive_logvar": primitive_logvar,
            "intent_state": intent_state,
            "logits": logits,
            "pose": torch.stack(poses, dim=1),
            "finger": torch.stack(fingers, dim=1),
        }

    @torch.no_grad()
    def predict_factors(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        return {k: out["logits"][k].argmax(dim=-1) for k in self.factor_keys}

    @torch.no_grad()
    def predict_factors_from_primitives(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        B, N, D = out["primitive_state"].shape
        prim_np = out["primitive_state"].detach().float().cpu().numpy().reshape(B * N, D)
        decoded = decode_factors_from_primitives(prim_np)
        return {
            k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["primitive_state"].device)
            for k in self.factor_keys
        }

    @torch.no_grad()
    def predict_factors_from_intent_state(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.predict_factors_from_primitives(emg)

    @torch.no_grad()
    def predict_factors_from_scalars(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.predict_factors_from_primitives(emg)

    @torch.no_grad()
    def predict_factors_from_pose(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        B, N, J, T = out["pose"].shape
        pose_np = out["pose"].detach().float().cpu().numpy().reshape(B * N, J, T).transpose(0, 2, 1)
        decoded = labeler_from_pose_batch(pose_np, window_sec=self.window_sec)
        return {k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["pose"].device) for k in self.factor_keys}

    @torch.no_grad()
    def predict_factors_from_fingers(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        B, N, Fg, T = out["finger"].shape
        finger_np = out["finger"].detach().float().cpu().numpy().reshape(B * N, Fg, T).transpose(0, 2, 1)
        decoded = labeler_from_finger_trajectory_batch(finger_np, window_sec=self.window_sec)
        return {k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["finger"].device) for k in self.factor_keys}

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def param_count(self) -> Dict[str, int]:
        def _count(module: Optional[nn.Module]) -> int:
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())

        primitive_head = (
            _count(self.envelope)
            + _count(self.fuse_norm)
            + _count(self.fuse_gate)
            + self.window_queries.numel()
            + _count(self.query_attn)
            + _count(self.primitive_mean)
            + _count(self.primitive_logvar)
            + _count(self.primitive_embed)
            + _count(self.factor_heads)
        )
        return {
            "encoder": _count(self.encoder),
            "intent_head": primitive_head,
            "primitive_head": primitive_head,
            "pose_decoder": _count(self.pose_decoder),
            "finger_trajectory_head": _count(self.finger_trajectory_head),
            "pose_teacher": 0,
            "temporal_decoder": _count(self.window_decoder),
            "domain_heads": 0,
            "total": _count(self),
        }


__all__ = ["PrimitiveEMGIntentModel", "EnvelopeBranch"]
