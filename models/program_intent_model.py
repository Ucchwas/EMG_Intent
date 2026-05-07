"""Session-bag semantic program-intent decoder for wrist EMG."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.program_intent import (
    HAND_CONTEXTS,
    MOVING_HANDS,
    MOTION_STYLES,
    OBJECT_CONTEXTS,
    PROGRAM_ACTION_FEATURE_DIM,
    PROGRAM_ACTION_TOKEN_COUNT,
    PROGRAM_POSE_FEATURE_DIM,
    PROGRAM_FAMILIES,
    PROGRAM_TAGS,
    STAGE_NAMES,
    stage_semantic_matrix,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from models.emg_encoder import EMGEncoder
from models.primitive_intent_model import EnvelopeBranch


class TimeDomainFeatureBranch(nn.Module):
    """Token-aligned MAV/RMS/waveform-length/zero-crossing EMG features."""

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
        y = F.avg_pool1d(x, kernel_size=self.samples_per_token, stride=self.samples_per_token, ceil_mode=True)
        if y.shape[-1] != target_tokens:
            y = F.interpolate(y, size=target_tokens, mode="linear", align_corners=False)
        return y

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


class TemporalConvBlock(nn.Module):
    def __init__(self, embed_dim: int, kernel: int = 9, dropout: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(embed_dim, embed_dim, kernel_size=kernel, padding=kernel // 2, groups=embed_dim)
        self.pw = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(F.gelu(self.dw(x.transpose(1, 2)))).transpose(1, 2)
        return self.norm(x + self.dropout(y))


class PoseProgramTeacher(nn.Module):
    """Pose/finger session-bag teacher used only for training diagnostics/distillation."""

    def __init__(self, cfg: Mapping[str, Any], embed_dim: int, hidden: int, metric_dim: int, dropout: float):
        super().__init__()
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        teacher_cfg = dict(model_cfg.get("program_teacher", {}) or {})
        in_dim = int(data_cfg.get("program_pose_feature_dim", PROGRAM_POSE_FEATURE_DIM))
        self.action_feature_dim = int(data_cfg.get("program_action_feature_dim", PROGRAM_ACTION_FEATURE_DIM))
        self.action_token_count = int(data_cfg.get("program_action_token_count", PROGRAM_ACTION_TOKEN_COUNT))
        teacher_hidden = int(teacher_cfg.get("hidden_dim", hidden))
        self.clip_encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, teacher_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(teacher_hidden, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(self.action_feature_dim),
            nn.Linear(self.action_feature_dim, teacher_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(teacher_hidden, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        heads = int(teacher_cfg.get("action_heads", 4))
        if embed_dim % heads != 0:
            heads = 1
        action_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=int(teacher_cfg.get("action_ffn_dim", 2 * teacher_hidden)),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_temporal = nn.TransformerEncoder(
            action_layer,
            num_layers=max(int(teacher_cfg.get("action_layers", 1)), 1),
            enable_nested_tensor=False,
        )
        self.action_token_head = nn.Linear(embed_dim, self.action_token_count)
        self.action_embedding_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, metric_dim),
        )
        self.action_hist_head = nn.Linear(hidden, self.action_token_count)
        self.bag_attn_pool = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, int(teacher_cfg.get("pool_hidden", teacher_hidden))),
            nn.Tanh(),
            nn.Linear(int(teacher_cfg.get("pool_hidden", teacher_hidden)), 1),
        )
        self.shared = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.family_head = nn.Linear(hidden, len(PROGRAM_FAMILIES))
        self.tag_head = nn.Linear(hidden, len(PROGRAM_TAGS))
        self.hand_context_head = nn.Linear(hidden, len(HAND_CONTEXTS))
        self.motion_style_head = nn.Linear(hidden, len(MOTION_STYLES))
        self.object_context_head = nn.Linear(hidden, len(OBJECT_CONTEXTS))
        self.moving_hand_head = nn.Linear(hidden, len(MOVING_HANDS))
        self.stage_head = nn.Linear(hidden, len(STAGE_NAMES))
        self.embedding_heads = nn.ModuleDict({
            "program": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "family": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "primitive": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "hand_context": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "stage": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
        })
        semantic_dim = (
            len(PROGRAM_FAMILIES) + len(PROGRAM_TAGS)
            + len(HAND_CONTEXTS) + len(MOTION_STYLES) + len(OBJECT_CONTEXTS)
        )
        self.register_buffer(
            "stage_semantic_features",
            torch.tensor(stage_semantic_matrix(), dtype=torch.float32),
            persistent=False,
        )
        self.stage_semantic_proj = nn.Sequential(
            nn.LayerNorm(semantic_dim),
            nn.Linear(semantic_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, metric_dim),
        )

    def forward(
        self,
        pose_features: Optional[torch.Tensor] = None,
        action_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        action_logits = None
        action_embeddings = None
        action_clip = None
        if action_features is not None:
            if action_features.dim() == 3:
                action_features = action_features.unsqueeze(1)
            ab, ak, an, ad = action_features.shape
            action = self.action_encoder(action_features.reshape(ab * ak * an, ad)).reshape(ab * ak, an, -1)
            action = self.action_temporal(action)
            action_logits = self.action_token_head(action).reshape(ab, ak, an, -1)
            action_embeddings = F.normalize(self.action_embedding_head(action), dim=-1).reshape(ab, ak, an, -1)
            action_clip = action.mean(dim=1).reshape(ab, ak, -1)
        if pose_features is None:
            if action_clip is None:
                raise ValueError("PoseProgramTeacher needs pose_features or action_features.")
            pose_features = action_clip.new_zeros(action_clip.shape[0], action_clip.shape[1], self.clip_encoder[0].normalized_shape[0])
        if pose_features.dim() == 2:
            pose_features = pose_features.unsqueeze(1)
        b, k, d = pose_features.shape
        clip = self.clip_encoder(pose_features.reshape(b * k, d)).reshape(b, k, -1)
        if action_clip is not None:
            if action_clip.shape[:2] != clip.shape[:2]:
                raise ValueError(f"action_features bag shape {tuple(action_clip.shape[:2])} != pose_features {tuple(clip.shape[:2])}")
            clip = clip + action_clip
        bag_attn = self.bag_attn_pool(clip).squeeze(-1)
        bag_weights = F.softmax(bag_attn, dim=-1)
        pooled = torch.sum(clip * bag_weights.unsqueeze(-1), dim=1)
        shared = self.shared(pooled)
        embeddings = {name: F.normalize(head(pooled), dim=-1) for name, head in self.embedding_heads.items()}
        clip_embeddings = {
            name: F.normalize(head(clip.reshape(b * k, -1)), dim=-1).reshape(b, k, -1)
            for name, head in self.embedding_heads.items()
        }
        semantic_proto = F.normalize(
            self.stage_semantic_proj(self.stage_semantic_features.to(device=pooled.device, dtype=pooled.dtype)),
            dim=-1,
        )
        tag_logits = self.tag_head(shared)
        action_hist_logits = self.action_hist_head(shared)
        clip_shared = self.shared(clip.reshape(b * k, -1))
        result = {
            "bag_weights": bag_weights,
            "pooled": pooled,
            "family_logits": self.family_head(shared),
            "tag_logits": tag_logits,
            "primitive_logits": tag_logits,
            "hand_context_logits": self.hand_context_head(shared),
            "motion_style_logits": self.motion_style_head(shared),
            "object_context_logits": self.object_context_head(shared),
            "moving_hand_logits": self.moving_hand_head(shared),
            "stage_logits": self.stage_head(shared),
            "action_hist_logits": action_hist_logits,
            "action_hist": F.softmax(action_hist_logits, dim=-1),
            "embeddings": embeddings,
            "clip_embeddings": clip_embeddings,
            "stage_semantic_prototypes": semantic_proto,
            "clip_logits": {
                "family_logits": self.family_head(clip_shared).reshape(b, k, -1),
                "tag_logits": self.tag_head(clip_shared).reshape(b, k, -1),
                "primitive_logits": self.tag_head(clip_shared).reshape(b, k, -1),
                "hand_context_logits": self.hand_context_head(clip_shared).reshape(b, k, -1),
                "motion_style_logits": self.motion_style_head(clip_shared).reshape(b, k, -1),
                "object_context_logits": self.object_context_head(clip_shared).reshape(b, k, -1),
                "moving_hand_logits": self.moving_hand_head(clip_shared).reshape(b, k, -1),
                "stage_logits": self.stage_head(clip_shared).reshape(b, k, -1),
            },
        }
        if action_logits is not None:
            result["action_token_logits"] = action_logits
            result["action_token_embeddings"] = action_embeddings
        return result


class ProgramIntentModel(nn.Module):
    """EMG clip/bag -> ontology factors, exact stage, and support-adaptable embeddings."""

    is_program_model = True

    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        enc_cfg = dict(model_cfg.get("encoder", {}))
        prog_cfg = dict(model_cfg.get("program_head", {}) or {})

        self.num_channels = int(data_cfg.get("num_channels", 16))
        sample_rate = float(data_cfg.get("sample_rate", 2000))
        self.clip_sec = float(data_cfg.get("program_clip_sec", data_cfg.get("clip_sec", 8.0)))
        self.clip_emg_len = int(round(self.clip_sec * sample_rate))
        self.action_token_count = int(data_cfg.get("program_action_token_count", PROGRAM_ACTION_TOKEN_COUNT))
        self.action_windows = max(
            int(round(self.clip_sec / max(float(data_cfg.get("program_action_window_sec", 1.0)), 1e-6))),
            1,
        )
        embed_dim = int(enc_cfg.pop("embed_dim", 384))
        self.embed_dim = embed_dim
        dropout = float(prog_cfg.get("dropout", 0.15))
        samples_per_token = int(prog_cfg.get("samples_per_token", 40))

        self.encoder = EMGEncoder(num_channels=self.num_channels, embed_dim=embed_dim, **enc_cfg)
        self.envelope = EnvelopeBranch(
            self.num_channels,
            embed_dim,
            samples_per_token=samples_per_token,
            dropout=dropout,
        )
        self.time_features = TimeDomainFeatureBranch(
            self.num_channels,
            embed_dim,
            samples_per_token=samples_per_token,
            dropout=dropout,
        )
        self.fuse_gate = nn.Sequential(nn.Linear(3 * embed_dim, embed_dim), nn.Sigmoid())
        self.fuse_norm = nn.LayerNorm(embed_dim)
        self.temporal_conv = nn.Sequential(*[
            TemporalConvBlock(embed_dim, kernel=int(k), dropout=dropout)
            for k in prog_cfg.get("temporal_kernels", [5, 9, 17])
        ])

        heads = int(prog_cfg.get("decoder_heads", 6))
        if embed_dim % heads != 0:
            heads = 1
        dec_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=int(prog_cfg.get("decoder_ffn_dim", 4 * embed_dim)),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            dec_layer,
            num_layers=max(int(prog_cfg.get("decoder_layers", 2)), 1),
            enable_nested_tensor=False,
        )
        self.attn_pool = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, int(prog_cfg.get("pool_hidden", embed_dim))),
            nn.Tanh(),
            nn.Linear(int(prog_cfg.get("pool_hidden", embed_dim)), 1),
        )
        self.bag_attn_pool = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, int(prog_cfg.get("bag_pool_hidden", prog_cfg.get("pool_hidden", embed_dim)))),
            nn.Tanh(),
            nn.Linear(int(prog_cfg.get("bag_pool_hidden", prog_cfg.get("pool_hidden", embed_dim))), 1),
        )

        hidden = int(prog_cfg.get("classifier_hidden", 512))
        metric_dim = int(prog_cfg.get("metric_dim", 128))
        self.use_pose_teacher = bool(prog_cfg.get("use_pose_teacher", True))
        self.shared = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.family_head = nn.Linear(hidden, len(PROGRAM_FAMILIES))
        self.tag_head = nn.Linear(hidden, len(PROGRAM_TAGS))
        self.hand_context_head = nn.Linear(hidden, len(HAND_CONTEXTS))
        self.motion_style_head = nn.Linear(hidden, len(MOTION_STYLES))
        self.object_context_head = nn.Linear(hidden, len(OBJECT_CONTEXTS))
        self.moving_hand_head = nn.Linear(hidden, len(MOVING_HANDS))
        self.stage_head = nn.Linear(hidden, len(STAGE_NAMES))
        self.action_token_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.action_token_head = nn.Linear(embed_dim, self.action_token_count)
        self.action_hist_head = nn.Linear(hidden, self.action_token_count)
        self.action_embedding_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, metric_dim),
        )
        self.diagnostic_heads = nn.ModuleDict({
            factor: nn.Linear(hidden, len(VOCAB[factor]))
            for factor in PROGRAM_KEYS
        })
        self.embedding_heads = nn.ModuleDict({
            "program": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "family": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "primitive": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "hand_context": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
            "stage": nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden), nn.GELU(), nn.Linear(hidden, metric_dim)),
        })
        semantic_dim = (
            len(PROGRAM_FAMILIES) + len(PROGRAM_TAGS)
            + len(HAND_CONTEXTS) + len(MOTION_STYLES) + len(OBJECT_CONTEXTS)
        )
        self.register_buffer(
            "stage_semantic_features",
            torch.tensor(stage_semantic_matrix(), dtype=torch.float32),
            persistent=False,
        )
        self.stage_semantic_proj = nn.Sequential(
            nn.LayerNorm(semantic_dim),
            nn.Linear(semantic_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, metric_dim),
        )
        self.pose_teacher = (
            PoseProgramTeacher(cfg, embed_dim=embed_dim, hidden=hidden, metric_dim=metric_dim, dropout=dropout)
            if self.use_pose_teacher else None
        )
        self.pose_teacher_frozen = False

    def set_pose_teacher_frozen(self, frozen: bool = True) -> None:
        """Freeze/unfreeze the pose-program teacher branch.

        The repaired v5 training path first optimizes the pose teacher, then
        freezes it and uses it as a stable distillation target for the EMG
        student.  Keeping this state on the model lets DDP/checkpoint/eval code
        share one forward path while preventing accidental teacher updates.

        We intentionally keep ``requires_grad=True`` even when frozen. DDP is
        constructed before the trainer switches from teacher pretraining to
        student training, so changing the parameter set after wrapping can make
        DDP expect missing reductions. The trainer excludes teacher parameters
        from the student optimizer and adds a zero-gradient teacher parameter
        term to the student loss, which keeps DDP bookkeeping complete without
        changing the frozen teacher weights.
        """
        self.pose_teacher_frozen = bool(frozen)
        if self.pose_teacher is None:
            return
        self.pose_teacher.train(not self.pose_teacher_frozen)
        for param in self.pose_teacher.parameters():
            param.requires_grad_(True)

    def pose_teacher_state_dict(self) -> Dict[str, torch.Tensor]:
        return self.pose_teacher.state_dict() if self.pose_teacher is not None else {}

    def load_pose_teacher_state_dict(self, state: Mapping[str, torch.Tensor], strict: bool = False):
        if self.pose_teacher is None:
            return [], list(state.keys())
        return self.pose_teacher.load_state_dict(state, strict=strict)

    def _run_pose_teacher(
        self,
        pose_features: Optional[torch.Tensor],
        pose_action_features: Optional[torch.Tensor],
    ) -> Optional[Dict[str, Any]]:
        if self.pose_teacher is None or (pose_features is None and pose_action_features is None):
            return None
        if self.pose_teacher_frozen:
            self.pose_teacher.eval()
            with torch.no_grad():
                return self.pose_teacher(pose_features, action_features=pose_action_features)
        return self.pose_teacher(pose_features, action_features=pose_action_features)

    def _action_subwindow_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, d = tokens.shape
        n = max(int(self.action_windows), 1)
        bounds = torch.linspace(0, t, n + 1, device=tokens.device).round().to(torch.long)
        chunks = []
        for i in range(n):
            start = int(bounds[i].item())
            end = int(bounds[i + 1].item())
            end = max(end, start + 1)
            start = min(start, t - 1)
            end = min(end, t)
            chunks.append(tokens[:, start:end, :].mean(dim=1))
        return torch.stack(chunks, dim=1)

    def _forward_clip(self, emg: torch.Tensor) -> Dict[str, Any]:
        enc = self.encoder.forward_features(emg)
        tokens = enc["tokens"]
        env = self.envelope(emg, tokens.shape[1])
        td = self.time_features(emg, tokens.shape[1])
        gate = self.fuse_gate(torch.cat([tokens, env, td], dim=-1))
        tokens = self.fuse_norm(tokens + gate * (env + td))
        tokens = self.temporal_conv(tokens)
        tokens = self.temporal_encoder(tokens)
        attn = self.attn_pool(tokens).squeeze(-1)
        weights = F.softmax(attn, dim=-1)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        # Run the bag pool on a length-1 bag so these parameters remain part of
        # the graph for clip-level ablations under DDP(find_unused=False).
        bag_weights = F.softmax(self.bag_attn_pool(pooled.unsqueeze(1)).squeeze(-1), dim=-1)
        pooled = torch.sum(pooled.unsqueeze(1) * bag_weights.unsqueeze(-1), dim=1)
        shared = self.shared(pooled)
        embeddings = {k: F.normalize(head(pooled), dim=-1) for k, head in self.embedding_heads.items()}
        semantic_proto = F.normalize(
            self.stage_semantic_proj(self.stage_semantic_features.to(device=pooled.device, dtype=pooled.dtype)),
            dim=-1,
        )
        action_states = self.action_token_proj(self._action_subwindow_tokens(tokens))
        action_logits = self.action_token_head(action_states)
        action_embeddings = F.normalize(self.action_embedding_head(action_states), dim=-1)
        tag_logits = self.tag_head(shared)
        action_hist_logits = self.action_hist_head(shared)
        return {
            "tokens": tokens,
            "action_states": action_states,
            "action_token_logits": action_logits,
            "action_token_embeddings": action_embeddings,
            "pool_weights": weights,
            "pooled": pooled,
            "family_logits": self.family_head(shared),
            "tag_logits": tag_logits,
            "primitive_logits": tag_logits,
            "hand_context_logits": self.hand_context_head(shared),
            "motion_style_logits": self.motion_style_head(shared),
            "object_context_logits": self.object_context_head(shared),
            "moving_hand_logits": self.moving_hand_head(shared),
            "stage_logits": self.stage_head(shared),
            "action_hist_logits": action_hist_logits,
            "action_hist": F.softmax(action_hist_logits, dim=-1),
            "diagnostic_logits": {factor: head(shared) for factor, head in self.diagnostic_heads.items()},
            "embeddings": embeddings,
            "stage_semantic_prototypes": semantic_proto,
        }

    def forward(
        self,
        emg: torch.Tensor,
        pose_features: Optional[torch.Tensor] = None,
        pose_action_features: Optional[torch.Tensor] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        if emg.dim() == 4:
            b, k, c, t = emg.shape
            clip_out = self._forward_clip(emg.reshape(b * k, c, t))
            clip_pooled = clip_out["pooled"].reshape(b, k, -1)
            bag_attn = self.bag_attn_pool(clip_pooled).squeeze(-1)
            bag_weights = F.softmax(bag_attn, dim=-1)
            pooled = torch.sum(clip_pooled * bag_weights.unsqueeze(-1), dim=1)
            shared = self.shared(pooled)
            embeddings = {name: F.normalize(head(pooled), dim=-1) for name, head in self.embedding_heads.items()}
            semantic_proto = F.normalize(
                self.stage_semantic_proj(self.stage_semantic_features.to(device=pooled.device, dtype=pooled.dtype)),
                dim=-1,
            )
            clip_logits = {
                "family_logits": clip_out["family_logits"].reshape(b, k, -1),
                "tag_logits": clip_out["tag_logits"].reshape(b, k, -1),
                "primitive_logits": clip_out["primitive_logits"].reshape(b, k, -1),
                "hand_context_logits": clip_out["hand_context_logits"].reshape(b, k, -1),
                "motion_style_logits": clip_out["motion_style_logits"].reshape(b, k, -1),
                "object_context_logits": clip_out["object_context_logits"].reshape(b, k, -1),
                "moving_hand_logits": clip_out["moving_hand_logits"].reshape(b, k, -1),
                "stage_logits": clip_out["stage_logits"].reshape(b, k, -1),
            }
            clip_diagnostic_logits = {
                factor: logits.reshape(b, k, -1)
                for factor, logits in clip_out.get("diagnostic_logits", {}).items()
            }
            clip_embeddings = {
                name: emb.reshape(b, k, -1)
                for name, emb in clip_out.get("embeddings", {}).items()
            }
            action_logits = clip_out["action_token_logits"].reshape(b, k, clip_out["action_token_logits"].shape[1], -1)
            action_embeddings = clip_out["action_token_embeddings"].reshape(
                b, k, clip_out["action_token_embeddings"].shape[1], -1
            )
            tag_logits = self.tag_head(shared)
            action_hist_logits = self.action_hist_head(shared)
            result = {
                "tokens": clip_out["tokens"].reshape(b, k, clip_out["tokens"].shape[1], -1),
                "action_token_logits": action_logits,
                "action_token_embeddings": action_embeddings,
                "clip_pool_weights": clip_out["pool_weights"].reshape(b, k, -1),
                "bag_weights": bag_weights,
                "pooled": pooled,
                "family_logits": self.family_head(shared),
                "tag_logits": tag_logits,
                "primitive_logits": tag_logits,
                "hand_context_logits": self.hand_context_head(shared),
                "motion_style_logits": self.motion_style_head(shared),
                "object_context_logits": self.object_context_head(shared),
                "moving_hand_logits": self.moving_hand_head(shared),
                "stage_logits": self.stage_head(shared),
                "action_hist_logits": action_hist_logits,
                "action_hist": F.softmax(action_hist_logits, dim=-1),
                "diagnostic_logits": {factor: head(shared) for factor, head in self.diagnostic_heads.items()},
                "embeddings": embeddings,
                "clip_embeddings": clip_embeddings,
                "stage_semantic_prototypes": semantic_proto,
                "clip_logits": clip_logits,
                "clip_diagnostic_logits": clip_diagnostic_logits,
            }
            teacher = self._run_pose_teacher(pose_features, pose_action_features)
            if teacher is not None:
                result["teacher"] = teacher
            return result
        result = self._forward_clip(emg)
        teacher = self._run_pose_teacher(pose_features, pose_action_features)
        if teacher is not None:
            result["teacher"] = teacher
        return result

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def param_count(self) -> Dict[str, int]:
        def _count(module: Optional[nn.Module]) -> int:
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())
        head = (
            _count(self.envelope) + _count(self.time_features) + _count(self.fuse_gate)
            + _count(self.fuse_norm) + _count(self.temporal_conv) + _count(self.temporal_encoder)
            + _count(self.attn_pool) + _count(self.bag_attn_pool) + _count(self.shared) + _count(self.family_head)
            + _count(self.tag_head) + _count(self.hand_context_head) + _count(self.motion_style_head)
            + _count(self.object_context_head) + _count(self.moving_hand_head) + _count(self.stage_head)
            + _count(self.action_token_proj) + _count(self.action_token_head) + _count(self.action_hist_head)
            + _count(self.action_embedding_head)
            + _count(self.diagnostic_heads) + _count(self.embedding_heads) + _count(self.stage_semantic_proj)
            + _count(self.pose_teacher)
        )
        return {
            "encoder": _count(self.encoder),
            "intent_head": head,
            "program_head": head,
            "pose_decoder": 0,
            "finger_trajectory_head": 0,
            "total": _count(self),
        }


__all__ = ["ProgramIntentModel", "PoseProgramTeacher"]
