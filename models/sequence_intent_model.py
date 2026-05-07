"""Clip-level sequence model for pose-contrastive, domain-robust EMG intent.

The public metric is still robust_v1 window F1. This model simply stops
treating each 1-second window as an isolated sample: a 4-second EMG clip is
encoded once, then multiple overlapping subwindows are decoded from the shared
token sequence.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.label_generator import (
    NUM_FINGERS,
    NUM_INTENT_STATE_TARGETS,
    NUM_JOINTS,
    labeler_from_finger_trajectory_batch,
    labeler_from_intent_state_batch,
    labeler_from_pose_batch,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from models.emg_encoder import EMGEncoder
from models.factor_heads import IntentHead
from models.finger_trajectory_head import FingerTrajectoryHead
from models.pose_decoder import PoseDecoder


class _GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: float):
        ctx.weight = float(weight)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.weight * grad_output, None


def grad_reverse(x: torch.Tensor, weight: float) -> torch.Tensor:
    if float(weight) <= 0:
        return x
    return _GradientReverse.apply(x, float(weight))


def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(tokens.dtype).unsqueeze(-1)
    return (tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class PoseTeacherEncoder(nn.Module):
    """Small pose/finger state encoder used only for contrastive alignment."""

    def __init__(self, embed_dim: int, num_joints: int = NUM_JOINTS, num_fingers: int = NUM_FINGERS, dropout: float = 0.1):
        super().__init__()
        in_dim = 3 * (int(num_joints) + int(num_fingers))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, pose: torch.Tensor, finger: torch.Tensor) -> torch.Tensor:
        # pose: (B, N, J, T), finger: (B, N, 5, T)
        x = torch.cat([pose, finger], dim=2)
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
        delta = x[..., -1] - x[..., 0]
        stats = torch.cat([mean, delta, std], dim=-1)
        return self.net(stats)


class SequenceEMGIntentModel(nn.Module):
    """EMG clip -> per-subwindow robust intent outputs."""

    is_sequence_model = True

    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        enc_cfg = dict(model_cfg.get("encoder", {}))
        head_cfg = dict(model_cfg.get("intent_head", model_cfg.get("scalar_head", {})))
        pose_cfg = dict(model_cfg.get("pose_decoder", {}))
        finger_cfg = dict(model_cfg.get("finger_trajectory_head", {}))
        seq_cfg = dict(model_cfg.get("temporal_intent_decoder", {}) or {})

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
        self.num_scalar_targets = NUM_INTENT_STATE_TARGETS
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

        self.encoder = EMGEncoder(
            num_channels=num_channels,
            embed_dim=embed_dim,
            **enc_cfg,
        )
        self.intent_head = IntentHead(
            embed_dim=embed_dim,
            classifier_hidden=int(head_cfg.get("classifier_hidden", head_cfg.get("hidden_dim", 256))),
            scalar_hidden=int(head_cfg.get("scalar_hidden", head_cfg.get("hidden_dim", 512))),
            scalar_num_layers=int(head_cfg.get("scalar_num_layers", head_cfg.get("num_layers", 3))),
            num_heads=int(head_cfg.get("num_heads", 4)),
            dropout=float(head_cfg.get("dropout", 0.1)),
            num_scalar_targets=NUM_INTENT_STATE_TARGETS,
            use_dynamics=bool(head_cfg.get("use_dynamics", True)),
            classifier_layers=int(head_cfg.get("classifier_layers", 1)),
        )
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
        self.pose_teacher = PoseTeacherEncoder(
            embed_dim=embed_dim,
            num_joints=num_joints,
            num_fingers=NUM_FINGERS,
            dropout=float(seq_cfg.get("teacher_dropout", head_cfg.get("dropout", 0.1))),
        )

        decoder_layers = int(seq_cfg.get("decoder_layers", 1))
        decoder_heads = int(seq_cfg.get("decoder_heads", max(1, int(head_cfg.get("num_heads", 4)))))
        if embed_dim % decoder_heads != 0:
            decoder_heads = 1
        self.window_pos = nn.Parameter(torch.zeros(1, max(self.num_subwindows, 1), embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=decoder_heads,
            dim_feedforward=int(seq_cfg.get("decoder_ffn_dim", 4 * embed_dim)),
            dropout=float(seq_cfg.get("decoder_dropout", head_cfg.get("dropout", 0.1))),
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.temporal_decoder = nn.TransformerEncoder(
            layer,
            num_layers=max(decoder_layers, 1),
            enable_nested_tensor=False,
        )
        self.temporal_state_delta = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, NUM_INTENT_STATE_TARGETS),
        )
        self.temporal_logit_delta = nn.ModuleDict({
            k: nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, len(VOCAB[k])))
            for k in PROGRAM_KEYS
        })
        nn.init.zeros_(self.temporal_state_delta[-1].weight)
        nn.init.zeros_(self.temporal_state_delta[-1].bias)
        for head in self.temporal_logit_delta.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

        cond_dim = sum(len(VOCAB[k]) for k in PROGRAM_KEYS)
        self.domain_condition = nn.Sequential(
            nn.LayerNorm(cond_dim),
            nn.Linear(cond_dim, embed_dim),
            nn.GELU(),
        )
        domain_hidden = int(seq_cfg.get("domain_hidden", embed_dim))
        self.domain_heads = nn.ModuleDict({
            "user": nn.Sequential(nn.LayerNorm(2 * embed_dim), nn.Linear(2 * embed_dim, domain_hidden), nn.GELU(), nn.Linear(domain_hidden, int(seq_cfg.get("domain_num_user_buckets", 128)))),
            "stage": nn.Sequential(nn.LayerNorm(2 * embed_dim), nn.Linear(2 * embed_dim, domain_hidden), nn.GELU(), nn.Linear(domain_hidden, int(seq_cfg.get("domain_num_stage_buckets", 128)))),
            "session": nn.Sequential(nn.LayerNorm(2 * embed_dim), nn.Linear(2 * embed_dim, domain_hidden), nn.GELU(), nn.Linear(domain_hidden, int(seq_cfg.get("domain_num_session_buckets", 512)))),
        })

    @property
    def scalar_head(self) -> nn.Module:
        return self.intent_head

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
        return torch.stack(masks, dim=1).contiguous()  # (B, N, T)

    def forward(
        self,
        emg: torch.Tensor,
        pose_targets: Optional[torch.Tensor] = None,
        finger_targets: Optional[torch.Tensor] = None,
        domain_grl_weight: float = 0.0,
    ) -> Dict[str, Any]:
        enc = self.encoder.forward_features(emg)
        tokens = enc["tokens"]
        masks = self._build_subwindow_masks(tokens)

        logits_lists: Dict[str, list[torch.Tensor]] = {k: [] for k in PROGRAM_KEYS}
        states = []
        poses = []
        fingers = []
        emg_window_tokens = []
        for i in range(self.num_subwindows):
            mask = masks[:, i, :]
            head_out = self.intent_head(tokens, mask)
            for key in PROGRAM_KEYS:
                logits_lists[key].append(head_out["logits"][key])
            states.append(head_out["intent_state"])
            poses.append(self.pose_decoder(tokens, mask))
            fingers.append(self.finger_trajectory_head(tokens, mask))
            emg_window_tokens.append(_masked_mean(tokens, mask))

        logits = {k: torch.stack(v, dim=1) for k, v in logits_lists.items()}
        intent_state = torch.stack(states, dim=1)
        pose = torch.stack(poses, dim=1)
        finger = torch.stack(fingers, dim=1)
        emg_window_tokens_t = torch.stack(emg_window_tokens, dim=1)

        temporal_tokens = self.temporal_decoder(
            emg_window_tokens_t + self.window_pos[:, :emg_window_tokens_t.shape[1], :]
        )
        intent_state = intent_state + self.temporal_state_delta(temporal_tokens)
        logits = {
            k: logits[k] + self.temporal_logit_delta[k](temporal_tokens)
            for k in PROGRAM_KEYS
        }

        out: Dict[str, Any] = {
            "tokens": tokens,
            "label_window_masks": masks,
            "emg_tokens": emg_window_tokens_t,
            "temporal_tokens": temporal_tokens,
            "logits": logits,
            "intent_state": intent_state,
            "pose": pose,
            "finger": finger,
        }
        if pose_targets is not None and finger_targets is not None:
            out["pose_tokens"] = self.pose_teacher(pose_targets, finger_targets)

        factor_probs = torch.cat(
            [F.softmax(logits[k], dim=-1).mean(dim=1) for k in PROGRAM_KEYS],
            dim=-1,
        ).detach()
        pooled_clip = tokens.mean(dim=1)
        if float(domain_grl_weight) <= 0.0:
            pooled_clip = pooled_clip.detach()
        cond = self.domain_condition(factor_probs)
        domain_feat = torch.cat([pooled_clip, cond], dim=-1)
        domain_feat = grad_reverse(domain_feat, float(domain_grl_weight))
        out["domain_logits"] = {name: head(domain_feat) for name, head in self.domain_heads.items()}
        return out

    @torch.no_grad()
    def predict_factors(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        return {k: out["logits"][k].argmax(dim=-1) for k in self.factor_keys}

    @torch.no_grad()
    def predict_factors_from_intent_state(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(emg)
        B, N, D = out["intent_state"].shape
        state_np = out["intent_state"].detach().float().cpu().numpy().reshape(B * N, D)
        decoded = labeler_from_intent_state_batch(state_np)
        return {
            k: torch.from_numpy(decoded[k].reshape(B, N)).to(out["intent_state"].device)
            for k in self.factor_keys
        }

    @torch.no_grad()
    def predict_factors_from_scalars(self, emg: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.predict_factors_from_intent_state(emg)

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
        def _count(module: nn.Module | None) -> int:
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())

        return {
            "encoder": _count(self.encoder),
            "intent_head": _count(self.intent_head),
            "pose_decoder": _count(self.pose_decoder),
            "finger_trajectory_head": _count(self.finger_trajectory_head),
            "pose_teacher": _count(self.pose_teacher),
            "temporal_decoder": _count(self.temporal_decoder) + _count(self.temporal_state_delta) + _count(self.temporal_logit_delta),
            "domain_heads": _count(self.domain_heads),
            "total": _count(self),
        }


__all__ = ["SequenceEMGIntentModel", "PoseTeacherEncoder", "grad_reverse"]
