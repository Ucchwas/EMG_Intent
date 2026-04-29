"""v7 classification-primary EMG intent model.

Path:
  EMG -> EMGEncoder -> { IntentHead -> {logits, scalars} }                 primary
                     -> { FingerTrajectoryHead -> (B, 5, T_target) flex } label-aligned aux
                     -> { PoseDecoder -> (B, 20, T_target) pose }         low-weight aux

The classifier is the primary inference path. The compact finger trajectory
head gives dense supervision on the exact variables used by the deterministic
labeler, while full-pose regression remains a diagnostic/regularizer.

Inference reports three factor F1 variants:
  * F1     — classifier argmax (v6.5 path, stays primary).
  * poseF1 — labeler(predicted pose), via `labeler_from_pose_batch`.
  * fF1    — labeler(predicted finger trajectory).
  * sF1    — labeler(predicted scalars), v6 diagnostic.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn

from data.label_generator import (
    NUM_JOINTS,
    NUM_FINGERS,
    NUM_INTENT_STATE_TARGETS,
    labeler_from_finger_trajectory_batch,
    labeler_from_intent_state_batch,
    labeler_from_pose_batch,
)
from data.vocab import PROGRAM_KEYS
from models.emg_encoder import EMGEncoder
from models.factor_heads import IntentHead
from models.finger_trajectory_head import FingerTrajectoryHead
from models.pose_decoder import PoseDecoder


class EMGIntentModel(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        enc_cfg = dict(model_cfg.get("encoder", {}))
        head_cfg = dict(model_cfg.get("intent_head", model_cfg.get("scalar_head", {})))
        pose_cfg = dict(model_cfg.get("pose_decoder", {}))
        finger_cfg = dict(model_cfg.get("finger_trajectory_head", {}))

        num_channels = int(data_cfg.get("num_channels", 16))
        num_joints = int(data_cfg.get("num_joints", NUM_JOINTS))
        window_sec = float(data_cfg.get("window_sec", 1.0))
        ctx_before = float(data_cfg.get("context_before_sec", 0.0))
        ctx_after = float(data_cfg.get("context_after_sec", 0.0))
        pose_target_hz = int(data_cfg.get("pose_target_hz", 30))
        embed_dim = int(enc_cfg.pop("embed_dim", 384))

        total_sec = max(window_sec + ctx_before + ctx_after, 1e-6)
        self.num_channels = num_channels
        self.num_joints = num_joints
        self.num_intent_state_targets = NUM_INTENT_STATE_TARGETS
        self.num_scalar_targets = NUM_INTENT_STATE_TARGETS
        self.window_sec = window_sec
        self.context_before_sec = ctx_before
        self.context_after_sec = ctx_after
        self.pose_target_hz = pose_target_hz
        self.pose_target_len = int(round(window_sec * pose_target_hz))
        self.embed_dim = embed_dim
        self.factor_keys = list(PROGRAM_KEYS)
        self.label_start_frac = ctx_before / total_sec
        self.label_end_frac = (ctx_before + window_sec) / total_sec

        self.encoder = EMGEncoder(
            num_channels=num_channels,
            embed_dim=embed_dim,
            **enc_cfg,
        )
        self.intent_head = IntentHead(
            embed_dim=embed_dim,
            classifier_hidden=int(head_cfg.get("classifier_hidden",
                                               head_cfg.get("hidden_dim", 256))),
            scalar_hidden=int(head_cfg.get("scalar_hidden",
                                           head_cfg.get("hidden_dim", 512))),
            scalar_num_layers=int(head_cfg.get("scalar_num_layers",
                                               head_cfg.get("num_layers", 3))),
            num_heads=int(head_cfg.get("num_heads", 4)),
            dropout=float(head_cfg.get("dropout", 0.1)),
            num_scalar_targets=NUM_INTENT_STATE_TARGETS,
            use_dynamics=bool(head_cfg.get("use_dynamics", False)),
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

    # Expose the head under both names so checkpoint code (which saves
    # `intent_head`) and older tooling (which expects `scalar_head`)
    # both work without a rename.
    @property
    def scalar_head(self) -> nn.Module:
        return self.intent_head

    def _build_label_window_mask(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T, _ = tokens.shape
        idx = torch.arange(T, device=tokens.device, dtype=torch.float32)
        center_frac = (idx + 0.5) / float(T)
        mask = (center_frac >= self.label_start_frac) & (center_frac < self.label_end_frac)
        if not bool(mask.any()):
            mask = torch.ones_like(mask)
        return mask.unsqueeze(0).expand(B, -1).contiguous()

    def forward(
        self,
        emg: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        enc = self.encoder.forward_features(emg)
        tokens = enc["tokens"]
        if label_window_mask is None:
            label_window_mask = self._build_label_window_mask(tokens)
        head_out = self.intent_head(tokens, label_window_mask)
        pose_pred = self.pose_decoder(tokens, label_window_mask)  # (B, J, T_target)
        finger_pred = self.finger_trajectory_head(tokens, label_window_mask)  # (B, 5, T_target)
        return {
            "tokens": tokens,
            "logits": head_out["logits"],
            "intent_state": head_out["intent_state"],
            "pose": pose_pred,
            "finger": finger_pred,
        }

    @torch.no_grad()
    def predict_factors(
        self,
        emg: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Primary inference path: per-factor classifier argmax."""
        out = self.forward(emg, label_window_mask=label_window_mask)
        return {k: out["logits"][k].argmax(dim=-1) for k in self.factor_keys}

    @torch.no_grad()
    def predict_factors_from_intent_state(
        self,
        emg: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Diagnostic path: decode factors via robust 13-D intent state."""
        out = self.forward(emg, label_window_mask=label_window_mask)
        state_np = out["intent_state"].detach().float().cpu().numpy()
        decoded = labeler_from_intent_state_batch(state_np)
        return {
            k: torch.from_numpy(decoded[k]).to(out["intent_state"].device)
            for k in self.factor_keys
        }

    @torch.no_grad()
    def predict_factors_from_scalars(
        self,
        emg: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Backward-compatible alias for the robust intent-state diagnostic."""
        return self.predict_factors_from_intent_state(emg, label_window_mask=label_window_mask)

    @torch.no_grad()
    def predict_factors_from_pose(
        self,
        emg: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Diagnostic path: decode factors via `labeler_from_pose_batch`."""
        out = self.forward(emg, label_window_mask=label_window_mask)
        pose_np = out["pose"].detach().float().cpu().numpy().transpose(0, 2, 1)
        decoded = labeler_from_pose_batch(pose_np, window_sec=self.window_sec)
        return {
            k: torch.from_numpy(decoded[k]).to(out["pose"].device)
            for k in self.factor_keys
        }

    @torch.no_grad()
    def predict_factors_from_fingers(
        self,
        emg: torch.Tensor,
        label_window_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Diagnostic path: decode factors from predicted finger trajectories."""
        out = self.forward(emg, label_window_mask=label_window_mask)
        finger_np = out["finger"].detach().float().cpu().numpy().transpose(0, 2, 1)
        decoded = labeler_from_finger_trajectory_batch(finger_np, window_sec=self.window_sec)
        return {
            k: torch.from_numpy(decoded[k]).to(out["finger"].device)
            for k in self.factor_keys
        }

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
            "total": _count(self),
        }
