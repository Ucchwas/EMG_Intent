"""Training loop for the v7 EMG intent model.

The real v7 run plateaued near 0.568 all-factor F1 while pose/finger/scalar
losses kept improving. This trainer now aims directly at the metric:

  * classification loss is a hard-label CE + soft focal CE blend;
  * early epochs keep dense pose/finger/scalar supervision;
  * later epochs shift weight toward hard classification boundaries;
  * validation evaluates raw and EMA weights and checkpoints the better one.

Auxiliary pose, finger trajectory, scalar, and margin losses remain useful
diagnostics and representation shapers, but the selected checkpoint is driven
only by all-factor held-out macro-F1.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from data.label_generator import (
    LABEL_THRESHOLDS,
    INTENT_INDEX_ACTIVITY_MAG,
    INTENT_INDEX_MEAN_FLEX,
    INTENT_INDEX_MOTION_DELTA,
    INTENT_SLICE_DELTA_FINGER,
    INTENT_SLICE_MEDIAN_FINGER,
    NUM_INTENT_STATE_TARGETS,
    labeler_from_finger_trajectory_batch,
    labeler_from_intent_state_batch,
    labeler_from_pose_batch,
    legacy_labeler_from_finger_trajectory_batch,
    resolve_label_thresholds,
)
from data.intent_primitives import (
    NUM_PRIMITIVE_TARGETS,
    PRIMITIVE_INDEX_ACTIVITY_MAG,
    PRIMITIVE_INDEX_MOTION_DELTA,
    PRIMITIVE_LABELS,
    primitive_to_intent_state_torch,
)
from data.intent_hierarchy import (
    NUM_HIER_INTENT_TARGETS,
    HIER_INDEX_ACTIVITY_MAG,
    HIER_INDEX_MEAN_FLEX,
    HIER_INDEX_MOTION_DELTA,
    HIER_INDEX_SPREAD,
    HIER_SLICE_DELTA,
    HIER_SLICE_EARLY,
    HIER_SLICE_LATE,
    HIER_SLICE_MEDIAN,
    decode_hierarchical_factors,
    hier_labeler_from_finger_trajectory_batch,
    hier_labeler_from_pose_batch,
    hier_state_to_intent_state_torch,
)
from data.vocab import PROGRAM_KEYS, VOCAB


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS":   "fingers_label",
    "MOTION":    "motion_label",
    "ACTIVITY":  "activity_label",
}

FACTOR_SOFT_KEYS = {
    "HANDSHAPE": "handshape_soft",
    "FINGERS":   "fingers_soft",
    "MOTION":    "motion_soft",
    "ACTIVITY":  "activity_soft",
}


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    if pred.size == 0:
        return 0.0
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(((pred == c) & (ref == c)).sum())
        fp = int(((pred == c) & (ref != c)).sum())
        fn = int(((pred != c) & (ref == c)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1s.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(sum(f1s) / max(len(f1s), 1))


def _support_query_indices(
    domain_groups: np.ndarray,
    session_groups: np.ndarray,
    support_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Support/query split for few-shot validation.

    Prefer session-disjoint support/query inside each user-stage domain. When a
    domain only has one session in a capped validation slice, fall back to a
    shuffled non-overlapping window split inside that domain.
    """
    rng = np.random.default_rng(seed)
    support_parts: List[np.ndarray] = []
    query_parts: List[np.ndarray] = []
    for gid in np.unique(domain_groups):
        idx = np.flatnonzero(domain_groups == gid)
        if idx.size < 2:
            continue
        sess = session_groups[idx]
        uniq_sess = np.unique(sess)
        if uniq_sess.size >= 2:
            rng.shuffle(uniq_sess)
            sup = []
            qry = []
            for sid in uniq_sess:
                sidx = idx[sess == sid]
                if sum(x.size for x in sup) < support_size:
                    sup.append(sidx)
                else:
                    qry.append(sidx)
            if not qry and len(sup) > 1:
                qry.append(sup.pop())
            sup_idx = np.concatenate(sup) if sup else np.zeros((0,), dtype=np.int64)
            qry_idx = np.concatenate(qry) if qry else np.zeros((0,), dtype=np.int64)
            if sup_idx.size > support_size:
                rng.shuffle(sup_idx)
                overflow = sup_idx[support_size:]
                sup_idx = sup_idx[:support_size]
                qry_idx = np.concatenate([qry_idx, overflow])
        else:
            order = idx.copy()
            rng.shuffle(order)
            n_support = min(int(support_size), max(order.size // 2, 0))
            sup_idx = order[:n_support]
            qry_idx = order[n_support:]
        if sup_idx.size and qry_idx.size:
            support_parts.append(sup_idx.astype(np.int64))
            query_parts.append(qry_idx.astype(np.int64))
    support = np.concatenate(support_parts) if support_parts else np.zeros((0,), dtype=np.int64)
    query = np.concatenate(query_parts) if query_parts else np.zeros((0,), dtype=np.int64)
    return support, query


def _fit_prototypes_np(emb: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    protos = []
    classes = []
    for cls in range(num_classes):
        sel = labels == cls
        if np.any(sel):
            p = emb[sel].mean(axis=0)
            p = p / max(float(np.linalg.norm(p)), 1e-8)
            protos.append(p.astype(np.float32))
            classes.append(cls)
    if not protos:
        return np.zeros((0, emb.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(protos, axis=0), np.asarray(classes, dtype=np.int64)


def _prototype_logits_np(
    emb: np.ndarray,
    protos: np.ndarray,
    classes: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    out = np.zeros((emb.shape[0], num_classes), dtype=np.float32)
    if emb.size == 0 or protos.size == 0:
        return out
    z = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    out[:, classes] = z @ protos.T
    return out


def _few_shot_local_prototype_f1(
    logits: Mapping[str, np.ndarray],
    embeddings: Mapping[str, np.ndarray],
    refs: Mapping[str, np.ndarray],
    domain_groups: np.ndarray,
    session_groups: np.ndarray,
    support_size: int,
    seed: int,
) -> tuple[float, Dict[str, float], int, int]:
    support, query = _support_query_indices(domain_groups, session_groups, support_size, seed)
    if support.size == 0 or query.size == 0:
        per = {
            key: _macro_f1(logits[key].argmax(axis=1).astype(np.int64), refs[key], len(VOCAB[key]))
            for key in PROGRAM_KEYS
        }
        return float(np.mean([per[k] for k in PROGRAM_KEYS])), per, int(support.size), int(query.size)

    per_factor: Dict[str, float] = {}
    support_domains = domain_groups[support]
    query_domains = domain_groups[query]
    weights = (0.5, 1.0, 2.0, 4.0)
    temps = (0.75, 1.0, 1.5)
    for key in PROGRAM_KEYS:
        num_classes = len(VOCAB[key])
        emb = embeddings.get(key)
        if emb is None or emb.size == 0:
            pred = logits[key][query].argmax(axis=1).astype(np.int64)
            per_factor[key] = _macro_f1(pred, refs[key][query], num_classes)
            continue

        global_protos, global_classes = _fit_prototypes_np(emb[support], refs[key][support], num_classes)
        proto_support = np.zeros((support.size, num_classes), dtype=np.float32)
        for gid in np.unique(support_domains):
            spos = np.flatnonzero(support_domains == gid)
            sidx = support[spos]
            protos, classes = _fit_prototypes_np(emb[sidx], refs[key][sidx], num_classes)
            if protos.shape[0] < 2:
                protos, classes = global_protos, global_classes
            proto_support[spos] = _prototype_logits_np(emb[sidx], protos, classes, num_classes)

        best_temp, best_weight, best_f1 = 1.0, 1.0, -1.0
        for temp in temps:
            for weight in weights:
                pred_s = (logits[key][support] / temp + weight * proto_support).argmax(axis=1)
                f1 = _macro_f1(pred_s.astype(np.int64), refs[key][support], num_classes)
                if f1 > best_f1:
                    best_f1 = f1
                    best_temp, best_weight = float(temp), float(weight)

        pred_q = np.zeros((query.size,), dtype=np.int64)
        for gid in np.unique(query_domains):
            qpos = np.flatnonzero(query_domains == gid)
            qidx = query[qpos]
            local_idx = support[support_domains == gid]
            protos, classes = _fit_prototypes_np(emb[local_idx], refs[key][local_idx], num_classes)
            if protos.shape[0] < 2:
                protos, classes = global_protos, global_classes
            proto_q = _prototype_logits_np(emb[qidx], protos, classes, num_classes)
            pred_q[qpos] = (logits[key][qidx] / best_temp + best_weight * proto_q).argmax(axis=1)
        per_factor[key] = _macro_f1(pred_q, refs[key][query], num_classes)
    return float(np.mean([per_factor[k] for k in PROGRAM_KEYS])), per_factor, int(support.size), int(query.size)


def _load_matching_state(module: nn.Module, state_dict: dict, name: str, rank: int = 0):
    current = module.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for key, value in state_dict.items():
        if key in current and tuple(current[key].shape) == tuple(value.shape):
            matched[key] = value
        else:
            skipped.append(key)
    module.load_state_dict(matched, strict=False)
    if rank == 0 and skipped:
        print(f"  Warning: skipped {len(skipped)} incompatible {name} parameter(s)")


def _build_intent_state_weights(group_weights: Mapping[str, float]) -> torch.Tensor:
    """Per-index weight vector of length NUM_INTENT_STATE_TARGETS."""
    w = torch.ones(NUM_INTENT_STATE_TARGETS, dtype=torch.float32)
    agg_w = float(group_weights.get("aggregate", 1.5))
    finger_w = float(group_weights.get("per_finger", 1.0))
    w.fill_(finger_w)
    w[INTENT_INDEX_MEAN_FLEX] = agg_w
    w[INTENT_INDEX_MOTION_DELTA] = agg_w
    w[INTENT_INDEX_ACTIVITY_MAG] = agg_w
    w = w * (NUM_INTENT_STATE_TARGETS / w.sum().clamp(min=1e-6))
    return w


def _build_primitive_weights(group_weights: Mapping[str, float]) -> torch.Tensor:
    """Per-index weight vector of length NUM_PRIMITIVE_TARGETS."""
    w = torch.ones(NUM_PRIMITIVE_TARGETS, dtype=torch.float32)
    endpoint_w = float(group_weights.get("endpoint", group_weights.get("aggregate", 1.5)))
    delta_w = float(group_weights.get("delta", 1.25))
    scalar_w = float(group_weights.get("primitive_scalar", group_weights.get("aggregate", 1.5)))
    w[0:10] = endpoint_w
    w[10:15] = delta_w
    w[15:] = scalar_w
    return w * (NUM_PRIMITIVE_TARGETS / w.sum().clamp(min=1e-6))


def _build_hier_state_weights(group_weights: Mapping[str, float]) -> torch.Tensor:
    """Per-index weight vector for hier_intent_v1's 24-D state."""
    w = torch.ones(NUM_HIER_INTENT_TARGETS, dtype=torch.float32)
    posture_w = float(group_weights.get("posture", group_weights.get("per_finger", 1.0)))
    endpoint_w = float(group_weights.get("endpoint", group_weights.get("aggregate", 1.5)))
    delta_w = float(group_weights.get("delta", 1.25))
    scalar_w = float(group_weights.get("hier_scalar", group_weights.get("aggregate", 1.5)))
    w[HIER_SLICE_MEDIAN] = posture_w
    w[HIER_SLICE_EARLY] = endpoint_w
    w[HIER_SLICE_LATE] = endpoint_w
    w[HIER_SLICE_DELTA] = delta_w
    w[HIER_INDEX_MEAN_FLEX] = scalar_w
    w[HIER_INDEX_SPREAD] = scalar_w
    w[HIER_INDEX_MOTION_DELTA] = scalar_w
    w[HIER_INDEX_ACTIVITY_MAG] = scalar_w
    return w * (NUM_HIER_INTENT_TARGETS / w.sum().clamp(min=1e-6))


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loaders: Mapping[str, Any],
        cfg: Mapping[str, Any],
        device: str = "cpu",
        rank: int = 0,
        world_size: int = 1,
        train_sampler=None,
    ):
        self.model = model
        self.raw_model = model.module if hasattr(model, "module") else model
        self.train_loader = train_loader
        self.val_loaders = dict(val_loaders)
        self.cfg = dict(cfg)
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.train_sampler = train_sampler

        train_cfg = dict(cfg.get("training", cfg))
        data_cfg = dict(cfg.get("data", {}))
        self.window_sec = float(data_cfg.get("window_sec", 1.0))
        self.save_dir = train_cfg.get("save_dir", "checkpoints")
        self.epochs = int(train_cfg.get("epochs", 100))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.grad_accum_steps = max(int(train_cfg.get("grad_accum_steps", 1)), 1)
        self.eval_every = int(train_cfg.get("eval_every_epoch", 1))
        self.eval_start_epoch = int(train_cfg.get("eval_start_epoch", 1))
        self.max_eval_batches = int(train_cfg.get("max_eval_batches", 0))
        self.eval_train_batches = int(train_cfg.get("eval_train_batches", 0))
        self.max_train_batches_per_epoch = int(train_cfg.get("max_train_batches_per_epoch", 0))
        self.log_every_steps = int(train_cfg.get("log_every_steps", 250))
        self.patience = int(train_cfg.get("patience", 0))
        self.nonfinite_patience = int(train_cfg.get("nonfinite_patience", 3))
        self.abort_below_f1_epoch = int(train_cfg.get("abort_below_f1_epoch", 0))
        self.abort_below_f1 = float(train_cfg.get("abort_below_f1", 0.0))

        # v7 multi-objective loss config.
        self.pose_loss_weight = float(train_cfg.get("pose_loss_weight", 2.0))
        self.vel_loss_weight = float(train_cfg.get("vel_loss_weight", 0.5))
        self.finger_loss_weight = float(train_cfg.get("finger_loss_weight", 1.5))
        self.finger_vel_loss_weight = float(train_cfg.get("finger_vel_loss_weight", 0.5))
        self.cls_loss_weight = float(train_cfg.get("cls_loss_weight", 1.0))
        self.intent_state_loss_weight = float(
            train_cfg.get("intent_state_loss_weight", train_cfg.get("reg_loss_weight", 0.3))
        )
        self.reg_loss_weight = self.intent_state_loss_weight
        self.margin_loss_weight = float(train_cfg.get("margin_loss_weight", 0.25))
        self.contrastive_weight = float(train_cfg.get("contrastive_weight", 0.0))
        self.supervised_contrastive_weight = float(train_cfg.get("supervised_contrastive_weight", 0.0))
        self.domain_adversarial_weight = float(train_cfg.get("domain_adversarial_weight", 0.0))
        self.domain_warmup_epochs = int(train_cfg.get("domain_warmup_epochs", 0))
        self.temporal_consistency_weight = float(train_cfg.get("temporal_consistency_weight", 0.0))
        self.group_dro_weight = float(train_cfg.get("group_dro_weight", 0.0))
        self.contrastive_temperature = float(train_cfg.get("contrastive_temperature", 0.10))
        self.soft_ce_weight = float(train_cfg.get("soft_ce_weight", 0.35))
        self.hard_ce_weight = float(train_cfg.get("hard_ce_weight", 0.65))
        self.hard_label_smoothing = float(train_cfg.get("hard_label_smoothing", 0.02))
        self.focal_gamma = float(train_cfg.get("focal_gamma", 2.0))
        self.margin_motion = float(train_cfg.get("motion_margin", 0.01))
        self.margin_activity = float(train_cfg.get("activity_margin", train_cfg.get("speed_margin", 0.02)))
        self.representation_warmup_epochs = int(train_cfg.get("representation_warmup_epochs", 0))
        self.warmup_cls_multiplier = float(train_cfg.get("warmup_cls_multiplier", 1.0))
        self.warmup_aux_multiplier = float(train_cfg.get("warmup_aux_multiplier", 1.0))
        self.warmup_reg_multiplier = float(train_cfg.get("warmup_reg_multiplier", 1.0))
        self.warmup_margin_multiplier = float(train_cfg.get("warmup_margin_multiplier", 1.0))
        self.finetune_start_epoch = int(train_cfg.get("classification_finetune_start_epoch", 12))
        self.finetune_cls_multiplier = float(train_cfg.get("finetune_cls_multiplier", 1.35))
        self.finetune_aux_multiplier = float(train_cfg.get("finetune_aux_multiplier", 0.30))
        self.finetune_reg_multiplier = float(train_cfg.get("finetune_reg_multiplier", 0.35))
        self.finetune_margin_multiplier = float(train_cfg.get("finetune_margin_multiplier", 1.0))
        self.eval_raw_and_ema = bool(train_cfg.get("eval_raw_and_ema", True))
        self.checkpoint_zero_weight = float(train_cfg.get("checkpoint_zero_shot_weight", 1.0))
        self.checkpoint_few_weight = float(train_cfg.get("checkpoint_few_shot_weight", 0.0))
        self.few_shot_eval_support = int(train_cfg.get("few_shot_eval_support", 0))
        self.save_best_zero_shot = bool(train_cfg.get("save_best_zero_shot", True))
        self.label_thresholds = resolve_label_thresholds(cfg)
        factor_weights_cfg = dict(train_cfg.get("factor_loss_weights", {}) or {})
        self.factor_loss_weights = {
            k: float(factor_weights_cfg.get(k, 1.0)) for k in PROGRAM_KEYS
        }
        self.huber_delta = float(train_cfg.get("huber_delta", 0.05))
        self.pose_huber_delta = float(train_cfg.get("pose_huber_delta", 0.03))
        self.vel_huber_delta = float(train_cfg.get("vel_huber_delta", 0.02))
        group_weights = dict(train_cfg.get("scalar_group_weights", {}) or {})
        self.intent_state_index_weights = _build_intent_state_weights(group_weights)
        self.primitive_index_weights = _build_primitive_weights(group_weights)
        self.hier_state_index_weights = _build_hier_state_weights(group_weights)
        self.primitive_nll_weight = float(train_cfg.get("primitive_nll_weight", 0.10))
        self.direction_loss_weight = float(train_cfg.get("direction_loss_weight", 0.75))
        self.prototype_loss_weight = float(train_cfg.get("prototype_loss_weight", 0.50))
        self.prototype_temperature = float(train_cfg.get("prototype_temperature", train_cfg.get("contrastive_temperature", 0.10)))
        self.episodic_prototype_loss = bool(train_cfg.get("episodic_prototype_loss", False))

        # Class-balanced weights. v6.5 default (inverse_sqrt, clipped [0.25, 4.0])
        # did not move SPEED off 92% majority collapse. v7 default is "inverse"
        # with a wider clip so minority classes actually get pulled.
        self.class_balance_mode = str(train_cfg.get("class_balance", "inverse")).lower()
        clip_cfg = train_cfg.get("class_weight_clip", [0.15, 6.5])
        if isinstance(clip_cfg, (list, tuple)) and len(clip_cfg) >= 2:
            self.class_weight_clip = (float(clip_cfg[0]), float(clip_cfg[1]))
        else:
            c = float(clip_cfg)
            self.class_weight_clip = (1.0 / max(c, 1.0), max(c, 1.0))
        user_class_weights: Dict[str, List[float]] = train_cfg.get("class_weights", {}) or {}
        self.class_weights: Dict[str, torch.Tensor] = {}
        for key in PROGRAM_KEYS:
            k = len(VOCAB[key])
            if key in user_class_weights and len(user_class_weights[key]) == k:
                self.class_weights[key] = torch.tensor(
                    user_class_weights[key], dtype=torch.float32
                )
            else:
                self.class_weights[key] = torch.ones(k, dtype=torch.float32)
        self._class_weights_learned = bool(user_class_weights)

        excl = train_cfg.get("mean_f1_exclude_factors") or []
        self.mean_f1_exclude = set(str(k) for k in excl)

        self.use_amp = ("cuda" in str(device)) and torch.cuda.is_available()
        amp_dtype_name = str(train_cfg.get("amp_dtype", "bfloat16")).lower()
        self.amp_dtype = torch.bfloat16 if amp_dtype_name in ("bf16", "bfloat16") else torch.float16
        self.scaler = (
            None
            if (self.amp_dtype is torch.bfloat16 or not self.use_amp)
            else torch.amp.GradScaler("cuda")
        )

        self.ema_decay = float(train_cfg.get("ema_decay", 0.999))
        self.use_ema = 0.0 < self.ema_decay < 1.0
        self.ema_start_epoch = int(train_cfg.get("ema_start_epoch", 1))
        self.ema_state: Dict[str, torch.Tensor] = {}
        self.ema_backup: Dict[str, torch.Tensor] | None = None

        os.makedirs(self.save_dir, exist_ok=True)

        pretrain_path = train_cfg.get("pretrain_encoder")
        if pretrain_path:
            self._load_pretrained_encoder(pretrain_path)

        base_lr = float(train_cfg.get("learning_rate", 1.5e-4))
        weight_decay = float(train_cfg.get("weight_decay", 1e-2))
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(params, lr=base_lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)

        train_batches = len(train_loader)
        if self.max_train_batches_per_epoch > 0:
            train_batches = min(train_batches, self.max_train_batches_per_epoch)
        self.train_batches_per_epoch = max(int(train_batches), 1)
        steps_per_epoch = max(math.ceil(self.train_batches_per_epoch / self.grad_accum_steps), 1)
        total_steps = max(self.epochs * steps_per_epoch, 1)
        warmup_steps = max(int(total_steps * float(train_cfg.get("warmup_ratio", 0.05))), 1)
        cosine_steps = max(total_steps - warmup_steps, 1)
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(self.optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps),
                CosineAnnealingLR(self.optimizer, T_max=cosine_steps, eta_min=1e-6),
            ],
            milestones=[warmup_steps],
        )

        if self.use_ema:
            self.ema_state = {
                name: p.detach().clone().float()
                for name, p in self.raw_model.named_parameters() if p.requires_grad
            }

        self.current_epoch = 1
        self.start_epoch = 1
        self.best_f1 = 0.0
        self.best_zero_f1 = 0.0
        self.patience_counter = 0
        self.nonfinite_streak = 0
        self.history: List[dict] = []
        self.last_eval_metrics: Dict[str, Any] = {}

    # --------------------------------------------------------- pretrained init
    def _load_pretrained_encoder(self, path: str):
        if not os.path.exists(path):
            if self.rank == 0:
                print(f"  [WARN] pretrain_encoder path not found: {path}")
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "encoder" in ckpt:
            state = ckpt["encoder"]
        elif "model" in ckpt:
            state = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
        else:
            state = ckpt
        _load_matching_state(self.raw_model.encoder, state, "pretrained encoder", self.rank)
        if self.rank == 0:
            print(f"  Loaded pretrained encoder from: {path}")

    # ------------------------------------------------------------------- ema
    def _update_ema(self):
        if not self.use_ema or self.current_epoch < self.ema_start_epoch:
            return
        with torch.no_grad():
            for name, param in self.raw_model.named_parameters():
                if not param.requires_grad or name not in self.ema_state:
                    continue
                self.ema_state[name].mul_(self.ema_decay).add_(param.detach().float(), alpha=1.0 - self.ema_decay)

    def _swap_in_ema_weights(self) -> bool:
        if not self.use_ema or self.ema_backup is not None:
            return False
        self.ema_backup = {}
        with torch.no_grad():
            for name, param in self.raw_model.named_parameters():
                if name not in self.ema_state:
                    continue
                self.ema_backup[name] = param.detach().clone()
                param.data.copy_(self.ema_state[name].to(device=param.device, dtype=param.dtype))
        return True

    def _restore_from_ema(self):
        if self.ema_backup is None:
            return
        with torch.no_grad():
            for name, param in self.raw_model.named_parameters():
                if name in self.ema_backup:
                    param.data.copy_(self.ema_backup[name])
        self.ema_backup = None

    # -------------------------------------------------------------------- ddp
    def _sync_any_true(self, flag: bool) -> bool:
        if self.world_size <= 1:
            return flag
        t = torch.tensor([int(flag)], dtype=torch.int32, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item())

    # ------------------------------------------------------------- checkpoint
    def save_checkpoint(self, tag: str, epoch: int, metrics: Mapping[str, Any]) -> str:
        if self.rank != 0:
            return ""
        path = os.path.join(self.save_dir, f"{tag}.pt")
        payload: Dict[str, Any] = {
            "epoch": epoch,
            "metrics": dict(metrics),
            "encoder": self.raw_model.encoder.state_dict(),
            "intent_head": (
                self.raw_model.intent_head.state_dict()
                if hasattr(self.raw_model, "intent_head") else {}
            ),
            "pose_decoder": self.raw_model.pose_decoder.state_dict(),
            "finger_trajectory_head": self.raw_model.finger_trajectory_head.state_dict(),
            "model_state": self.raw_model.state_dict(),
            "class_weights": {k: v.cpu().tolist() for k, v in self.class_weights.items()},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "ema_state": self.ema_state if self.use_ema else None,
            "ema_decay": self.ema_decay,
            "selected_weight_mode": metrics.get(
                "weight_mode", metrics.get("eval_weight_mode", "ema" if self.use_ema else "raw")
            ),
            "best_f1": self.best_f1,
            "best_zero_f1": self.best_zero_f1,
            "last_eval_metrics": dict(self.last_eval_metrics),
        }
        torch.save(payload, path)
        score = metrics.get("checkpoint_score", metrics.get("mean_f1", 0.0))
        zero = metrics.get("mean_f1", metrics.get("zero_shot_mean_f1", 0.0))
        few = metrics.get("few_shot_f1", metrics.get("few_shot_mean_f1", 0.0))
        print(f"  Saved -> {path}  (epoch={epoch}, score={score:.3f}, zero={zero:.3f}, few={few:.3f})")
        return path

    def load_checkpoint(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if ckpt.get("model_state"):
            _load_matching_state(self.raw_model, ckpt["model_state"], "model", self.rank)
            if self.rank == 0:
                print(f"  Loaded full model_state from {path}")
            # Continue loading optimizer/metadata below; component loads are
            # still useful for older checkpoints without full model_state.
        _load_matching_state(self.raw_model.encoder, ckpt["encoder"], "encoder", self.rank)
        head_state = ckpt.get("intent_head") or ckpt.get("scalar_head")
        if head_state is not None and hasattr(self.raw_model, "intent_head"):
            _load_matching_state(self.raw_model.intent_head, head_state, "intent_head", self.rank)
        pose_state = ckpt.get("pose_decoder")
        if pose_state is not None:
            _load_matching_state(self.raw_model.pose_decoder, pose_state, "pose_decoder", self.rank)
        finger_state = ckpt.get("finger_trajectory_head")
        if finger_state is not None and hasattr(self.raw_model, "finger_trajectory_head"):
            _load_matching_state(
                self.raw_model.finger_trajectory_head,
                finger_state,
                "finger_trajectory_head",
                self.rank,
            )
        cw = ckpt.get("class_weights") or {}
        for key in PROGRAM_KEYS:
            if key in cw and len(cw[key]) == len(VOCAB[key]):
                self.class_weights[key] = torch.tensor(cw[key], dtype=torch.float32)
        self._class_weights_learned = bool(cw)
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            except ValueError as exc:
                if self.rank == 0:
                    print(f"  Warning: skipped optimizer state ({exc})")
        if "scheduler" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
            except Exception:
                pass
        if self.scaler is not None and ckpt.get("scaler") is not None:
            self.scaler.load_state_dict(ckpt["scaler"])
        if self.use_ema and ckpt.get("ema_state"):
            self.ema_state = {
                name: value.to(device=self.device, dtype=torch.float32)
                for name, value in ckpt["ema_state"].items()
            }
        self.start_epoch = int(ckpt.get("epoch", 1)) + 1
        self.best_f1 = float(ckpt.get("best_f1", 0.0))
        self.best_zero_f1 = float(ckpt.get("best_zero_f1", 0.0))
        if ckpt.get("last_eval_metrics"):
            self.last_eval_metrics = dict(ckpt["last_eval_metrics"])
        if self.rank == 0:
            print(f"  Resumed from {path} at epoch {self.start_epoch}")

    # ------------------------------------------------------------ class-balance
    def _fit_class_weights(self):
        """One-pass over the train loader → inverse-sqrt class frequencies.

        Called once at start of training if the user hasn't configured
        explicit `class_weights` in the config. We use inverse-sqrt rather
        than inverse-frequency to avoid over-correcting the long tail.
        """
        if self._class_weights_learned or self.class_balance_mode == "none":
            return
        counts: Dict[str, np.ndarray] = {
            k: np.zeros(len(VOCAB[k]), dtype=np.int64) for k in PROGRAM_KEYS
        }
        seen = 0
        max_seen = max(int(self.cfg.get("training", {}).get("class_balance_max_samples", 8192)), 256)
        for batch in self.train_loader:
            mask = batch.get("window_mask")
            mask_np = mask.cpu().numpy().reshape(-1).astype(bool) if torch.is_tensor(mask) else None
            bs = int(mask_np.sum()) if mask_np is not None else int(batch["emg"].shape[0])
            for key in PROGRAM_KEYS:
                lab = batch[FACTOR_LABEL_KEYS[key]].cpu().numpy().reshape(-1)
                if mask_np is not None:
                    lab = lab[mask_np]
                counts[key] += np.bincount(lab, minlength=len(VOCAB[key]))
            seen += bs
            if seen >= max_seen:
                break
        if self.world_size > 1:
            for key in PROGRAM_KEYS:
                t = torch.tensor(counts[key], dtype=torch.float64, device=self.device)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                counts[key] = t.cpu().numpy().astype(np.int64)
        lo, hi = self.class_weight_clip
        for key in PROGRAM_KEYS:
            c = counts[key].astype(np.float64)
            mode = self.class_balance_mode
            if mode == "inverse":
                w = 1.0 / np.maximum(c, 1.0)
            elif mode == "inverse_sqrt":
                w = 1.0 / np.sqrt(np.maximum(c, 1.0))
            else:
                w = np.ones_like(c)
            # Normalize so mean weight = 1 → loss magnitudes comparable.
            w = w * (len(w) / max(w.sum(), 1e-8))
            w = np.clip(w, lo, hi)
            w = w * (len(w) / max(w.sum(), 1e-8))
            self.class_weights[key] = torch.tensor(w, dtype=torch.float32)
        self._class_weights_learned = True
        if self.rank == 0:
            print(f"  Class-balance weights ({self.class_balance_mode}, clipped [{lo:.2f}, {hi:.2f}]):")
            for key in PROGRAM_KEYS:
                wv = self.class_weights[key].tolist()
                parts = [f"{VOCAB[key][i]}={wv[i]:.2f}" for i in range(len(wv))]
                print(f"    {key:<10s}  " + "  ".join(parts))

    # ----------------------------------------------------------------- losses
    def _window_mask(self, batch: Dict[str, Any], device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
        mask = batch.get("window_mask")
        if not torch.is_tensor(mask):
            return None
        out = mask.reshape(-1).bool()
        if device is not None:
            out = out.to(device)
        return out

    @staticmethod
    def _flatten_seq_tensor(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() >= 3:
            y = x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])
        elif x.dim() == 2 and mask is not None and x.shape[0] * x.shape[1] == mask.numel():
            y = x.reshape(-1)
        else:
            y = x
        if mask is not None and y.shape[0] == mask.numel():
            y = y[mask]
        return y

    def _forward_model(self, batch: Dict[str, Any], domain_grl_weight: float = 0.0) -> Dict[str, Any]:
        emg = batch.get("emg_clip", batch["emg"])
        if bool(getattr(self.raw_model, "is_sequence_model", False)):
            return self.model(
                emg,
                pose_targets=batch.get("pose_target_normed"),
                finger_targets=batch.get("finger_target_normed"),
                domain_grl_weight=domain_grl_weight,
            )
        return self.model(emg)

    def _domain_lambda(self, epoch: int) -> float:
        if self.domain_adversarial_weight <= 0:
            return 0.0
        if epoch <= self.domain_warmup_epochs:
            return 0.0
        denom = max(self.epochs - self.domain_warmup_epochs, 1)
        p = min(max((epoch - self.domain_warmup_epochs) / denom, 0.0), 1.0)
        return float(2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)

    def _cls_loss(self, logits: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Hard CE + soft focal CE per factor, class-weighted.

        Returns: {factor_key: scalar loss, "total": weighted sum}
        """
        first_logits = next(iter(logits.values()))
        mask = self._window_mask(batch, first_logits.device) if first_logits.dim() == 3 else None
        losses: Dict[str, torch.Tensor] = {}
        total = 0.0
        denom = 0.0
        soft_total = 0.0
        hard_total = 0.0
        ce_denom = max(self.soft_ce_weight + self.hard_ce_weight, 1e-6)
        for key in PROGRAM_KEYS:
            logit = self._flatten_seq_tensor(logits[key], mask)
            soft = self._flatten_seq_tensor(batch[FACTOR_SOFT_KEYS[key]].to(logit.device), mask).to(logit.dtype)
            log_p = F.log_softmax(logit, dim=-1)
            cw = self.class_weights[key].to(device=logit.device, dtype=logit.dtype)  # (K,)
            prob = log_p.exp()
            focal = (1.0 - prob).clamp(min=0.0).pow(self.focal_gamma)
            per_class = -(soft * log_p) * focal * cw.view(1, -1)
            norm = (soft * cw.view(1, -1)).sum(dim=-1).clamp(min=1e-6)
            soft_loss = (per_class.sum(dim=-1) / norm).mean()

            hard = self._flatten_seq_tensor(batch[FACTOR_LABEL_KEYS[key]].to(logit.device), mask).long()
            hard_loss = F.cross_entropy(
                logit,
                hard,
                weight=cw,
                label_smoothing=max(self.hard_label_smoothing, 0.0),
            )
            loss = (self.soft_ce_weight * soft_loss + self.hard_ce_weight * hard_loss) / ce_denom
            losses[key] = loss
            fw = float(self.factor_loss_weights.get(key, 1.0))
            total = total + fw * loss
            soft_total = soft_total + fw * soft_loss
            hard_total = hard_total + fw * hard_loss
            denom += fw
        losses["total"] = total / max(denom, 1e-6)
        losses["soft_total"] = soft_total / max(denom, 1e-6)
        losses["hard_total"] = hard_total / max(denom, 1e-6)
        return losses

    def _reg_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Weighted Huber over robust_v1 intent-state outputs."""
        if pred.dim() == 3:
            pred = pred.reshape(pred.shape[0] * pred.shape[1], pred.shape[2])
            target = target.reshape(target.shape[0] * target.shape[1], target.shape[2])
        w = self.intent_state_index_weights.to(device=pred.device, dtype=pred.dtype)
        per_elem = F.smooth_l1_loss(pred, target, beta=self.huber_delta, reduction="none")
        return (per_elem * w.unsqueeze(0)).mean()

    def _primitive_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        logvar: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Weighted primitive_v2 Huber plus optional diagonal uncertainty NLL."""
        if pred.dim() == 3:
            pred = pred.reshape(pred.shape[0] * pred.shape[1], pred.shape[2])
            target = target.reshape(target.shape[0] * target.shape[1], target.shape[2])
            if logvar is not None:
                logvar = logvar.reshape(logvar.shape[0] * logvar.shape[1], logvar.shape[2])
        w = self.primitive_index_weights.to(device=pred.device, dtype=pred.dtype)
        huber = F.smooth_l1_loss(pred, target, beta=self.huber_delta, reduction="none")
        loss = (huber * w.unsqueeze(0)).mean()
        if logvar is not None and self.primitive_nll_weight > 0.0:
            lv = logvar.to(dtype=pred.dtype).clamp(-6.0, 3.0)
            nll = 0.5 * (torch.exp(-lv) * (pred - target).pow(2) + lv)
            loss = loss + self.primitive_nll_weight * (nll * w.unsqueeze(0)).mean()
        return loss

    def _hier_state_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Weighted Huber over hier_intent_v1 24-D state."""
        if pred.dim() == 3:
            pred = pred.reshape(pred.shape[0] * pred.shape[1], pred.shape[2])
            target = target.reshape(target.shape[0] * target.shape[1], target.shape[2])
        w = self.hier_state_index_weights.to(device=pred.device, dtype=pred.dtype)
        per_elem = F.smooth_l1_loss(pred, target, beta=self.huber_delta, reduction="none")
        return (per_elem * w.unsqueeze(0)).mean()

    def _pose_loss(self, pose_pred: torch.Tensor, pose_tgt: torch.Tensor) -> torch.Tensor:
        """Huber on normalized pose (B, 20, T) in [0, 1]."""
        return F.smooth_l1_loss(pose_pred, pose_tgt, beta=self.pose_huber_delta)

    def _velocity_loss(self, pose_pred: torch.Tensor, pose_tgt: torch.Tensor) -> torch.Tensor:
        """Huber on first-order temporal difference — the anti-collapse term.

        Without this, the pose decoder learns to predict the mean-pose
        per window and gets low Huber but zero velocity. This is what
        killed v5's pose decoder. The velocity target is computed from
        the GT pose in the same Huber form."""
        if pose_pred.shape[-1] < 2:
            return pose_pred.new_zeros(())
        vel_pred = pose_pred[..., 1:] - pose_pred[..., :-1]
        vel_tgt = pose_tgt[..., 1:] - pose_tgt[..., :-1]
        return F.smooth_l1_loss(vel_pred, vel_tgt, beta=self.vel_huber_delta)

    def _finger_loss(self, finger_pred: torch.Tensor, finger_tgt: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(finger_pred, finger_tgt, beta=self.pose_huber_delta)

    def _finger_velocity_loss(self, finger_pred: torch.Tensor, finger_tgt: torch.Tensor) -> torch.Tensor:
        if finger_pred.shape[-1] < 2:
            return finger_pred.new_zeros(())
        vel_pred = finger_pred[..., 1:] - finger_pred[..., :-1]
        vel_tgt = finger_tgt[..., 1:] - finger_tgt[..., :-1]
        return F.smooth_l1_loss(vel_pred, vel_tgt, beta=self.vel_huber_delta)

    def _threshold_margin_loss(self, intent_state: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        """Push robust state predictions across deterministic labeler margins."""
        mask = self._window_mask(batch, intent_state.device) if intent_state.dim() == 3 else None
        intent_state = self._flatten_seq_tensor(intent_state, mask)
        motion_delta = intent_state[:, INTENT_INDEX_MOTION_DELTA]
        activity_mag = intent_state[:, INTENT_INDEX_ACTIVITY_MAG]
        motion = self._flatten_seq_tensor(batch[FACTOR_LABEL_KEYS["MOTION"]].to(intent_state.device), mask).long()
        activity_label = self._flatten_seq_tensor(batch[FACTOR_LABEL_KEYS["ACTIVITY"]].to(intent_state.device), mask).long()

        dead = float(self.label_thresholds.get("motion_delta_hold_max", LABEL_THRESHOLDS["motion_delta_hold_max"]))
        activity_thr = float(self.label_thresholds.get("activity_move_min", LABEL_THRESHOLDS["activity_move_min"]))
        motion_margin = max(self.margin_motion, 0.0)
        activity_margin = max(self.margin_activity, 0.0)

        losses = []
        extend = motion == VOCAB["MOTION"].index("extend")
        flex = motion == VOCAB["MOTION"].index("flex")
        hold = motion == VOCAB["MOTION"].index("hold")
        if extend.any():
            losses.append(F.relu(motion_delta[extend] + dead + motion_margin).pow(2).mean())
        if flex.any():
            losses.append(F.relu(dead + motion_margin - motion_delta[flex]).pow(2).mean())
        if hold.any():
            hold_target = max(dead - motion_margin, 0.0)
            losses.append(F.relu(motion_delta[hold].abs() - hold_target).pow(2).mean())

        stable = activity_label == VOCAB["ACTIVITY"].index("stable")
        moving = activity_label == VOCAB["ACTIVITY"].index("moving")
        if stable.any():
            losses.append(F.relu(activity_mag[stable] - max(activity_thr - activity_margin, 0.0)).pow(2).mean())
        if moving.any():
            losses.append(F.relu(activity_thr + activity_margin - activity_mag[moving]).pow(2).mean())
        if not losses:
            return intent_state.new_zeros(())
        return torch.stack(losses).mean()

    def _contrastive_loss(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        emg_tokens = outputs.get("emg_tokens")
        pose_tokens = outputs.get("pose_tokens")
        if emg_tokens is None or pose_tokens is None:
            ref = outputs["intent_state"]
            return ref.new_zeros(())
        mask = self._window_mask(batch, emg_tokens.device)
        emg_flat = self._flatten_seq_tensor(emg_tokens, mask)
        pose_flat = self._flatten_seq_tensor(pose_tokens, mask)
        if emg_flat.shape[0] < 2:
            return emg_flat.new_zeros(())
        emg_flat = F.normalize(emg_flat, dim=-1)
        pose_flat = F.normalize(pose_flat, dim=-1)
        logits = emg_flat @ pose_flat.t() / max(self.contrastive_temperature, 1e-4)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

    def _supervised_contrastive_loss(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        tokens = outputs.get("emg_tokens")
        if tokens is None:
            return outputs["intent_state"].new_zeros(())
        mask = self._window_mask(batch, tokens.device)
        z = self._flatten_seq_tensor(tokens, mask)
        if z.shape[0] < 3:
            return z.new_zeros(())
        code = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        mult = 1
        for key in PROGRAM_KEYS:
            lab = self._flatten_seq_tensor(batch[FACTOR_LABEL_KEYS[key]].to(z.device), mask).long()
            code = code + lab * mult
            mult *= len(VOCAB[key])
        z = F.normalize(z, dim=-1)
        sim = z @ z.t() / max(self.contrastive_temperature, 1e-4)
        eye = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
        pos = (code[:, None] == code[None, :]) & ~eye
        valid = pos.any(dim=1)
        if not bool(valid.any()):
            return z.new_zeros(())
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim).masked_fill(eye, 0.0)
        denom = exp_sim.sum(dim=1).clamp(min=1e-8)
        numer = (exp_sim * pos.to(exp_sim.dtype)).sum(dim=1).clamp(min=1e-8)
        return -(torch.log(numer / denom)[valid]).mean()

    def _direction_loss(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        logits = outputs.get("direction_logits")
        if logits is None or "direction_label" not in batch or "direction_mask" not in batch:
            return outputs["intent_state"].new_zeros(())
        mask = self._window_mask(batch, logits.device) if logits.dim() == 3 else None
        logit = self._flatten_seq_tensor(logits, mask)
        label = self._flatten_seq_tensor(batch["direction_label"].to(logit.device), mask).long()
        dmask = self._flatten_seq_tensor(batch["direction_mask"].to(logit.device), mask).bool()
        if not bool(dmask.any()):
            return logit.new_zeros(())
        return F.cross_entropy(logit[dmask], label[dmask], label_smoothing=max(self.hard_label_smoothing, 0.0))

    def _prototype_loss(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        embeddings = outputs.get("factor_embeddings") or {}
        if not embeddings:
            return outputs["intent_state"].new_zeros(())
        losses = []
        for key in PROGRAM_KEYS:
            if key not in embeddings:
                continue
            emb = embeddings[key]
            mask = self._window_mask(batch, emb.device) if emb.dim() == 3 else None
            z = self._flatten_seq_tensor(emb, mask)
            y = self._flatten_seq_tensor(batch[FACTOR_LABEL_KEYS[key]].to(z.device), mask).long()
            if z.shape[0] < 2:
                continue
            z = F.normalize(z, dim=-1)
            classes = torch.arange(len(VOCAB[key]), device=z.device)
            if self.episodic_prototype_loss and z.shape[0] >= 4:
                support_mask = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
                query_mask = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
                for cls in classes:
                    idx = torch.nonzero(y == cls, as_tuple=False).flatten()
                    if idx.numel() < 2:
                        continue
                    idx = idx[torch.randperm(idx.numel(), device=z.device)]
                    cut = max(1, idx.numel() // 2)
                    support_mask[idx[:cut]] = True
                    query_mask[idx[cut:]] = True
                if bool(support_mask.any()) and bool(query_mask.any()):
                    z_support, y_support = z[support_mask], y[support_mask]
                    z_query, y_query = z[query_mask], y[query_mask]
                    protos = []
                    present = []
                    for cls in classes:
                        sel = y_support == cls
                        if bool(sel.any()):
                            protos.append(F.normalize(z_support[sel].mean(dim=0), dim=0))
                            present.append(cls)
                    if len(protos) >= 2:
                        proto = torch.stack(protos, dim=0)
                        present_t = torch.stack(present, dim=0)
                        remap = torch.full((len(VOCAB[key]),), -1, dtype=torch.long, device=z.device)
                        remap[present_t] = torch.arange(present_t.numel(), device=z.device)
                        valid = remap[y_query] >= 0
                        if bool(valid.any()):
                            logits = z_query[valid] @ proto.t() / max(self.prototype_temperature, 1e-4)
                            losses.append(F.cross_entropy(logits, remap[y_query[valid]]))
                            continue
            protos = []
            present = []
            for cls in classes:
                sel = y == cls
                if bool(sel.any()):
                    protos.append(F.normalize(z[sel].mean(dim=0), dim=0))
                    present.append(cls)
            if len(protos) < 2:
                continue
            proto = torch.stack(protos, dim=0)
            present_t = torch.stack(present, dim=0)
            remap = torch.full((len(VOCAB[key]),), -1, dtype=torch.long, device=z.device)
            remap[present_t] = torch.arange(present_t.numel(), device=z.device)
            valid = remap[y] >= 0
            if not bool(valid.any()):
                continue
            logits = z[valid] @ proto.t() / max(self.prototype_temperature, 1e-4)
            losses.append(F.cross_entropy(logits, remap[y[valid]]))
        if not losses:
            return outputs["intent_state"].new_zeros(())
        return torch.stack(losses).mean()

    def _domain_loss(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        domain_logits = outputs.get("domain_logits") or {}
        if not domain_logits:
            return outputs["intent_state"].new_zeros(())
        losses = []
        key_map = {"user": "user_idx", "stage": "stage_idx", "session": "session_idx"}
        for name, logits in domain_logits.items():
            label_key = key_map.get(name)
            if label_key not in batch:
                continue
            labels = batch[label_key].to(logits.device).long() % logits.shape[-1]
            losses.append(F.cross_entropy(logits, labels))
        if not losses:
            return outputs["intent_state"].new_zeros(())
        return torch.stack(losses).mean()

    def _temporal_consistency_loss(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        if "intent_state_v3" in outputs and "intent_state_v3" in batch:
            state = outputs["intent_state_v3"]
            target = batch["intent_state_v3"]
        else:
            state = outputs.get("primitive_state", outputs.get("intent_state"))
            target = batch.get("primitive_targets" if "primitive_state" in outputs else "intent_state_targets")
        if state is None or target is None or state.dim() != 3 or state.shape[1] < 2:
            return state.new_zeros(()) if torch.is_tensor(state) else torch.tensor(0.0, device=self.device)
        target = target.to(device=state.device, dtype=state.dtype)
        pred_diff = state[:, 1:, :] - state[:, :-1, :]
        tgt_diff = target[:, 1:, :] - target[:, :-1, :]
        loss = F.smooth_l1_loss(pred_diff, tgt_diff, beta=self.huber_delta)
        prob_losses = []
        for key in PROGRAM_KEYS:
            p = F.softmax(outputs["logits"][key], dim=-1)
            prob_losses.append((p[:, 1:, :] - p[:, :-1, :]).pow(2).mean())
        return loss + 0.1 * torch.stack(prob_losses).mean()

    def _group_dro_loss(self, logits: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> torch.Tensor:
        first_logits = next(iter(logits.values()))
        if first_logits.dim() != 3:
            return first_logits.new_zeros(())
        mask = self._window_mask(batch, first_logits.device)
        per_factor = []
        for key in PROGRAM_KEYS:
            logit = self._flatten_seq_tensor(logits[key], mask)
            hard = self._flatten_seq_tensor(batch[FACTOR_LABEL_KEYS[key]].to(logit.device), mask).long()
            cw = self.class_weights[key].to(device=logit.device, dtype=logit.dtype)
            per_factor.append(F.cross_entropy(logit, hard, weight=cw, reduction="none"))
        per_window = torch.stack(per_factor, dim=0).mean(dim=0)
        B, N = first_logits.shape[:2]
        group = (batch["user_idx"].to(first_logits.device).long() * 100000 + batch["stage_idx"].to(first_logits.device).long())
        group = group[:, None].expand(B, N).reshape(-1)
        if mask is not None:
            group = group[mask]
        losses = []
        for gid in torch.unique(group):
            sel = group == gid
            if bool(sel.any()):
                losses.append(per_window[sel].mean())
        if not losses:
            return first_logits.new_zeros(())
        return torch.stack(losses).max()

    def _loss_stage(self, epoch: int) -> str:
        if self.representation_warmup_epochs > 0 and epoch <= self.representation_warmup_epochs:
            return "representation_warmup"
        if self.finetune_start_epoch > 0 and epoch >= self.finetune_start_epoch:
            return "classification_finetune"
        return "joint_training"

    def _active_loss_weights(self, epoch: int) -> Dict[str, float]:
        """Loss schedule: learn finger/state physics first, classify second."""
        weights = {
            "pose": self.pose_loss_weight,
            "vel": self.vel_loss_weight,
            "finger": self.finger_loss_weight,
            "finger_vel": self.finger_vel_loss_weight,
            "cls": self.cls_loss_weight,
            "reg": self.reg_loss_weight,
            "margin": self.margin_loss_weight,
            "contrastive": self.contrastive_weight,
            "supcon": self.supervised_contrastive_weight,
            "domain": self.domain_adversarial_weight,
            "temporal": self.temporal_consistency_weight,
            "group_dro": self.group_dro_weight,
        }
        stage = self._loss_stage(epoch)
        if stage == "representation_warmup":
            weights["pose"] *= self.warmup_aux_multiplier
            weights["vel"] *= self.warmup_aux_multiplier
            weights["finger"] *= self.warmup_aux_multiplier
            weights["finger_vel"] *= self.warmup_aux_multiplier
            weights["reg"] *= self.warmup_reg_multiplier
            weights["margin"] *= self.warmup_margin_multiplier
            weights["cls"] *= self.warmup_cls_multiplier
        elif stage == "classification_finetune":
            weights["pose"] *= self.finetune_aux_multiplier
            weights["vel"] *= self.finetune_aux_multiplier
            weights["finger"] *= self.finetune_aux_multiplier
            weights["finger_vel"] *= self.finetune_aux_multiplier
            weights["reg"] *= self.finetune_reg_multiplier
            weights["margin"] *= self.finetune_margin_multiplier
            weights["cls"] *= self.finetune_cls_multiplier
        return weights

    # ---------------------------------------------------------------- train
    def _train_epoch(self, epoch: int) -> Dict[str, Any]:
        self.model.train()
        active_weights = self._active_loss_weights(epoch)

        n_steps = 0
        skipped_nonfinite = 0
        nonfinite_reason = ""
        unstable = False
        micro_steps = 0
        accum = self.grad_accum_steps

        sum_loss = 0.0
        sum_cls = 0.0
        sum_cls_soft = 0.0
        sum_cls_hard = 0.0
        sum_reg = 0.0
        sum_pose = 0.0
        sum_vel = 0.0
        sum_finger = 0.0
        sum_finger_vel = 0.0
        sum_margin = 0.0
        sum_contrastive = 0.0
        sum_supcon = 0.0
        sum_domain = 0.0
        sum_temporal = 0.0
        sum_group_dro = 0.0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_steps = 0
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        loader_len = self.train_batches_per_epoch
        for step, batch in enumerate(self.train_loader, start=1):
            if step > loader_len:
                break
            moved: Dict[str, Any] = {}
            for k, v in batch.items():
                if torch.is_tensor(v):
                    moved[k] = v.to(self.device, non_blocking=True)
                else:
                    moved[k] = v
            batch = moved

            input_key = "emg_clip" if "emg_clip" in batch else "emg"
            bad_input = not torch.isfinite(batch[input_key]).all().item()
            if self._sync_any_true(bad_input):
                skipped_nonfinite += 1
                nonfinite_reason = "input_batch"
                self.optimizer.zero_grad(set_to_none=True)
                micro_steps = 0
                if skipped_nonfinite >= self.nonfinite_patience:
                    unstable = True
                    break
                continue

            micro_steps += 1
            is_accum_step = (micro_steps == accum) or (step == loader_len)
            divisor = micro_steps if is_accum_step else accum
            domain_lambda = self._domain_lambda(epoch)

            def _compute_losses(outputs):
                cls_losses = self._cls_loss(outputs["logits"], batch)
                direction_loss = self._direction_loss(outputs, batch)
                if "intent_state_v3" in outputs and "intent_state_v3" in batch:
                    hier_tgt = batch["intent_state_v3"].to(outputs["intent_state_v3"].dtype)
                    reg_loss = self._hier_state_loss(outputs["intent_state_v3"], hier_tgt)
                    margin_state = hier_state_to_intent_state_torch(outputs["intent_state_v3"].float())
                elif "primitive_state" in outputs and "primitive_targets" in batch:
                    primitive_tgt = batch["primitive_targets"].to(outputs["primitive_state"].dtype)
                    reg_loss = self._primitive_loss(
                        outputs["primitive_state"],
                        primitive_tgt,
                        outputs.get("primitive_logvar"),
                    )
                    margin_state = primitive_to_intent_state_torch(outputs["primitive_state"].float())
                else:
                    state_tgt = batch["intent_state_targets"].to(outputs["intent_state"].dtype)
                    reg_loss = self._reg_loss(outputs["intent_state"], state_tgt)
                    margin_state = outputs["intent_state"].float()
                pose_tgt = batch["pose_target_normed"].to(outputs["pose"].dtype)
                pose_loss = self._pose_loss(outputs["pose"], pose_tgt)
                vel_loss = self._velocity_loss(outputs["pose"], pose_tgt)
                finger_tgt = batch["finger_target_normed"].to(outputs["finger"].dtype)
                finger_loss = self._finger_loss(outputs["finger"], finger_tgt)
                finger_vel_loss = self._finger_velocity_loss(outputs["finger"], finger_tgt)
                margin_loss = self._threshold_margin_loss(margin_state, batch)
                contrastive_loss = self._contrastive_loss(outputs, batch)
                supcon_loss = (
                    self._supervised_contrastive_loss(outputs, batch)
                    + self.prototype_loss_weight * self._prototype_loss(outputs, batch)
                )
                domain_loss = self._domain_loss(outputs, batch)
                temporal_loss = self._temporal_consistency_loss(outputs, batch)
                group_dro_loss = self._group_dro_loss(outputs["logits"], batch)
                total = (
                    active_weights["pose"] * pose_loss
                    + active_weights["vel"] * vel_loss
                    + active_weights["finger"] * finger_loss
                    + active_weights["finger_vel"] * finger_vel_loss
                    + active_weights["cls"] * (cls_losses["total"] + self.direction_loss_weight * direction_loss)
                    + active_weights["reg"] * reg_loss
                    + active_weights["margin"] * margin_loss
                    + active_weights["contrastive"] * contrastive_loss
                    + active_weights["supcon"] * supcon_loss
                    + active_weights["domain"] * domain_loss
                    + active_weights["temporal"] * temporal_loss
                    + active_weights["group_dro"] * group_dro_loss
                )
                return (
                    total, cls_losses, reg_loss, pose_loss, vel_loss,
                    finger_loss, finger_vel_loss, margin_loss,
                    contrastive_loss, supcon_loss, domain_loss,
                    temporal_loss, group_dro_loss,
                )

            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    outputs = self._forward_model(batch, domain_grl_weight=domain_lambda)
                    (
                        loss_val, cls_losses, reg_loss, pose_loss, vel_loss,
                        finger_loss, finger_vel_loss, margin_loss,
                        contrastive_loss, supcon_loss, domain_loss,
                        temporal_loss, group_dro_loss,
                    ) = _compute_losses(outputs)
            else:
                outputs = self._forward_model(batch, domain_grl_weight=domain_lambda)
                (
                    loss_val, cls_losses, reg_loss, pose_loss, vel_loss,
                    finger_loss, finger_vel_loss, margin_loss,
                    contrastive_loss, supcon_loss, domain_loss,
                    temporal_loss, group_dro_loss,
                ) = _compute_losses(outputs)

            if self._sync_any_true(not torch.isfinite(loss_val).all().item()):
                skipped_nonfinite += 1
                nonfinite_reason = "loss"
                self.optimizer.zero_grad(set_to_none=True)
                micro_steps = 0
                if skipped_nonfinite >= self.nonfinite_patience:
                    unstable = True
                    break
                continue

            loss = loss_val / divisor
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if is_accum_step:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, self.grad_clip)
                grad_norm_val = float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm)
                if self._sync_any_true(not math.isfinite(grad_norm_val)):
                    skipped_nonfinite += 1
                    nonfinite_reason = "grad_norm"
                    self.optimizer.zero_grad(set_to_none=True)
                    micro_steps = 0
                    if skipped_nonfinite >= self.nonfinite_patience:
                        unstable = True
                        break
                    continue
                grad_norm_sum += grad_norm_val
                grad_norm_max = max(grad_norm_max, grad_norm_val)
                grad_norm_steps += 1

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self._update_ema()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                micro_steps = 0

            sum_loss += float(loss_val.detach().item())
            sum_cls += float(cls_losses["total"].detach().item())
            sum_cls_soft += float(cls_losses["soft_total"].detach().item())
            sum_cls_hard += float(cls_losses["hard_total"].detach().item())
            sum_reg += float(reg_loss.detach().item())
            sum_pose += float(pose_loss.detach().item())
            sum_vel += float(vel_loss.detach().item())
            sum_finger += float(finger_loss.detach().item())
            sum_finger_vel += float(finger_vel_loss.detach().item())
            sum_margin += float(margin_loss.detach().item())
            sum_contrastive += float(contrastive_loss.detach().item())
            sum_supcon += float(supcon_loss.detach().item())
            sum_domain += float(domain_loss.detach().item())
            sum_temporal += float(temporal_loss.detach().item())
            sum_group_dro += float(group_dro_loss.detach().item())
            n_steps += 1
            if self.rank == 0 and self.log_every_steps > 0 and step % self.log_every_steps == 0:
                elapsed_step = time.time() - t0
                rate = elapsed_step / max(step, 1)
                remaining = max(loader_len - step, 0) * rate
                print(
                    f"    train step {step:5d}/{loader_len}  "
                    f"loss={sum_loss / max(n_steps, 1):.4f}  "
                    f"cls={sum_cls / max(n_steps, 1):.4f}  "
                    f"~{remaining / 60.0:.1f}m remaining",
                    flush=True,
                )

        elapsed = time.time() - t0
        if self.world_size > 1:
            stats = torch.tensor(
                [sum_loss, sum_cls, sum_cls_soft, sum_cls_hard,
                 sum_reg, sum_pose, sum_vel,
                 sum_finger, sum_finger_vel, sum_margin,
                 sum_contrastive, sum_supcon, sum_domain, sum_temporal, sum_group_dro,
                 float(n_steps),
                 float(skipped_nonfinite),
                 grad_norm_sum, grad_norm_max, float(grad_norm_steps)],
                dtype=torch.float64, device=self.device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            sum_loss = float(stats[0].item())
            sum_cls = float(stats[1].item())
            sum_cls_soft = float(stats[2].item())
            sum_cls_hard = float(stats[3].item())
            sum_reg = float(stats[4].item())
            sum_pose = float(stats[5].item())
            sum_vel = float(stats[6].item())
            sum_finger = float(stats[7].item())
            sum_finger_vel = float(stats[8].item())
            sum_margin = float(stats[9].item())
            sum_contrastive = float(stats[10].item())
            sum_supcon = float(stats[11].item())
            sum_domain = float(stats[12].item())
            sum_temporal = float(stats[13].item())
            sum_group_dro = float(stats[14].item())
            n_steps = max(int(stats[15].item()), 1)
            skipped_nonfinite = int(stats[16].item())
            grad_norm_sum = float(stats[17].item())
            grad_norm_max = max(grad_norm_max, float(stats[18].item()))
            grad_norm_steps = max(int(stats[19].item()), 1)
            unstable = self._sync_any_true(unstable)

        n = max(n_steps, 1)
        return {
            "epoch": epoch,
            "loss": sum_loss / n,
            "cls_loss": sum_cls / n,
            "cls_soft_loss": sum_cls_soft / n,
            "cls_hard_loss": sum_cls_hard / n,
            "reg_loss": sum_reg / n,
            "pose_loss": sum_pose / n,
            "vel_loss": sum_vel / n,
            "finger_loss": sum_finger / n,
            "finger_vel_loss": sum_finger_vel / n,
            "margin_loss": sum_margin / n,
            "contrastive_loss": sum_contrastive / n,
            "supcon_loss": sum_supcon / n,
            "domain_loss": sum_domain / n,
            "temporal_loss": sum_temporal / n,
            "group_dro_loss": sum_group_dro / n,
            "domain_lambda": self._domain_lambda(epoch),
            "lr": self.scheduler.get_last_lr()[0],
            "time_s": elapsed,
            "skipped_nonfinite": skipped_nonfinite,
            "grad_norm_mean": grad_norm_sum / max(grad_norm_steps, 1),
            "grad_norm_max": grad_norm_max,
            "nonfinite_reason": nonfinite_reason,
            "unstable": bool(unstable),
            "loss_stage": self._loss_stage(epoch),
            "active_loss_weights": active_weights,
        }

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def _eval_split(self, loader, split_name: str, max_batches: int = 0) -> Dict[str, Any]:
        if len(loader.dataset) == 0:
            return {
                "mean_f1": 0.0,
                "per_factor_f1": {k: 0.0 for k in PROGRAM_KEYS},
                "mean_sf1": 0.0,
                "per_factor_sf1": {k: 0.0 for k in PROGRAM_KEYS},
                "mean_posef1": 0.0,
                "per_factor_posef1": {k: 0.0 for k in PROGRAM_KEYS},
                "mean_ff1": 0.0,
                "per_factor_ff1": {k: 0.0 for k in PROGRAM_KEYS},
                "legacy_mean_ff1": 0.0,
                "legacy_per_factor_ff1": {k: 0.0 for k in ("HANDSHAPE", "FINGERS", "MOTION", "SPEED")},
                "scalar_mae": 0.0,
                "intent_state_mae": 0.0,
                "per_scalar_mae": [0.0] * NUM_INTENT_STATE_TARGETS,
                "pose_mae": 0.0,
                "finger_mae": 0.0,
                "n_samples": 0,
            }

        self.model.eval()
        cls_preds = {k: [] for k in PROGRAM_KEYS}
        state_preds = {k: [] for k in PROGRAM_KEYS}
        pose_preds = {k: [] for k in PROGRAM_KEYS}
        finger_preds = {k: [] for k in PROGRAM_KEYS}
        refs = {k: [] for k in PROGRAM_KEYS}
        logits_for_cal = {k: [] for k in PROGRAM_KEYS}
        embeddings_for_cal = {k: [] for k in PROGRAM_KEYS}
        domain_groups: List[np.ndarray] = []
        session_groups: List[np.ndarray] = []
        legacy_keys = ("HANDSHAPE", "FINGERS", "MOTION", "SPEED")
        legacy_finger_preds = {k: [] for k in legacy_keys}
        legacy_refs = {k: [] for k in legacy_keys}
        state_abs_sum = np.zeros(NUM_INTENT_STATE_TARGETS, dtype=np.float64)
        state_count = 0
        pose_abs_sum = 0.0
        pose_el_count = 0
        finger_abs_sum = 0.0
        finger_el_count = 0
        n_samples = 0

        for i, batch in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
                break
            input_key = "emg_clip" if "emg_clip" in batch else "emg"
            emg = batch[input_key].to(self.device, non_blocking=True)

            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    outputs = self.raw_model(emg)
            else:
                outputs = self.raw_model(emg)

            mask = batch.get("window_mask")
            mask_np = mask.reshape(-1).cpu().numpy().astype(bool) if torch.is_tensor(mask) else None
            base_user = batch["user_idx"].reshape(-1).cpu().numpy().astype(np.int64)
            base_stage = batch["stage_idx"].reshape(-1).cpu().numpy().astype(np.int64)
            base_session = batch["session_idx"].reshape(-1).cpu().numpy().astype(np.int64)

            state_pred_t = outputs["intent_state"].float().cpu()
            state_tgt_t = batch["intent_state_targets"].float().cpu()
            if state_pred_t.dim() == 3:
                state_pred_t = state_pred_t.reshape(-1, state_pred_t.shape[-1])
                state_tgt_t = state_tgt_t.reshape(-1, state_tgt_t.shape[-1])
                if mask_np is not None:
                    state_pred_t = state_pred_t[mask_np]
                    state_tgt_t = state_tgt_t[mask_np]
            state_pred = state_pred_t.numpy()
            state_tgt = state_tgt_t.numpy()
            if mask_np is not None:
                nwin = int(mask.shape[1])
                domain = (base_user[:, None] * 1000 + base_stage[:, None]).repeat(nwin, axis=1).reshape(-1)
                session = base_session[:, None].repeat(nwin, axis=1).reshape(-1)
                domain_groups.append(domain[mask_np])
                session_groups.append(session[mask_np])
            else:
                domain_groups.append(base_user * 1000 + base_stage)
                session_groups.append(base_session)

            pose_pred_t = outputs["pose"].float().cpu()
            pose_tgt_t = batch["pose_target_normed"].float().cpu()
            if pose_pred_t.dim() == 4:
                pose_pred_t = pose_pred_t.reshape(-1, pose_pred_t.shape[-2], pose_pred_t.shape[-1])
                pose_tgt_t = pose_tgt_t.reshape(-1, pose_tgt_t.shape[-2], pose_tgt_t.shape[-1])
                if mask_np is not None:
                    pose_pred_t = pose_pred_t[mask_np]
                    pose_tgt_t = pose_tgt_t[mask_np]
            pose_pred_np = pose_pred_t.numpy().transpose(0, 2, 1)
            pose_tgt_np = pose_tgt_t.numpy().transpose(0, 2, 1)

            finger_pred_t = outputs["finger"].float().cpu()
            finger_tgt_t = batch["finger_target_normed"].float().cpu()
            if finger_pred_t.dim() == 4:
                finger_pred_t = finger_pred_t.reshape(-1, finger_pred_t.shape[-2], finger_pred_t.shape[-1])
                finger_tgt_t = finger_tgt_t.reshape(-1, finger_tgt_t.shape[-2], finger_tgt_t.shape[-1])
                if mask_np is not None:
                    finger_pred_t = finger_pred_t[mask_np]
                    finger_tgt_t = finger_tgt_t[mask_np]
            finger_pred_np = finger_pred_t.numpy().transpose(0, 2, 1)
            finger_tgt_np = finger_tgt_t.numpy().transpose(0, 2, 1)

            if "intent_state_v3" in outputs:
                hier_pred_t = outputs["intent_state_v3"].float().cpu()
                if hier_pred_t.dim() == 3:
                    hier_pred_t = hier_pred_t.reshape(-1, hier_pred_t.shape[-1])
                    if mask_np is not None:
                        hier_pred_t = hier_pred_t[mask_np]
                decoded_s = decode_hierarchical_factors(
                    hier_pred_t.numpy(),
                    thresholds=self.label_thresholds,
                )
            else:
                decoded_s = labeler_from_intent_state_batch(state_pred, thresholds=self.label_thresholds)
            decoded_p = hier_labeler_from_pose_batch(
                pose_pred_np, thresholds=self.label_thresholds
            )
            decoded_f = hier_labeler_from_finger_trajectory_batch(
                finger_pred_np, thresholds=self.label_thresholds
            )
            decoded_legacy_f = legacy_labeler_from_finger_trajectory_batch(
                finger_pred_np, window_sec=self.window_sec, thresholds=self.label_thresholds
            )
            for key in PROGRAM_KEYS:
                logit_t = outputs["logits"][key].float().cpu()
                pred_t = logit_t.argmax(dim=-1)
                ref_t = batch[FACTOR_LABEL_KEYS[key]].cpu()
                emb_t = None
                emb_pack = outputs.get("factor_embeddings") or {}
                if key in emb_pack:
                    emb_t = emb_pack[key].float().cpu()
                if pred_t.dim() == 2:
                    logit_t = logit_t.reshape(-1, logit_t.shape[-1])
                    pred_t = pred_t.reshape(-1)
                    ref_t = ref_t.reshape(-1)
                    if emb_t is not None:
                        emb_t = emb_t.reshape(-1, emb_t.shape[-1])
                    if mask_np is not None:
                        logit_t = logit_t[mask_np]
                        pred_t = pred_t[mask_np]
                        ref_t = ref_t[mask_np]
                        if emb_t is not None:
                            emb_t = emb_t[mask_np]
                cls_preds[key].append(pred_t.numpy())
                logits_for_cal[key].append(logit_t.numpy())
                if emb_t is not None:
                    embeddings_for_cal[key].append(emb_t.numpy())
                state_preds[key].append(decoded_s[key])
                pose_preds[key].append(decoded_p[key])
                finger_preds[key].append(decoded_f[key])
                refs[key].append(ref_t.numpy())
            for key in legacy_keys:
                legacy_finger_preds[key].append(decoded_legacy_f[key])
                legacy_ref_t = batch[f"legacy_{key.lower()}_label"].cpu()
                if legacy_ref_t.dim() == 2:
                    legacy_ref_t = legacy_ref_t.reshape(-1)
                    if mask_np is not None:
                        legacy_ref_t = legacy_ref_t[mask_np]
                legacy_refs[key].append(legacy_ref_t.numpy())

            state_abs_sum += np.abs(state_pred - state_tgt).sum(axis=0)
            state_count += state_pred.shape[0]
            pose_abs_sum += float(np.abs(pose_pred_np - pose_tgt_np).sum())
            pose_el_count += int(pose_pred_np.size)
            finger_abs_sum += float(np.abs(finger_pred_np - finger_tgt_np).sum())
            finger_el_count += int(finger_pred_np.size)
            n_samples += state_pred.shape[0]

        per_factor_f1: Dict[str, float] = {}
        per_factor_sf1: Dict[str, float] = {}
        per_factor_posef1: Dict[str, float] = {}
        per_factor_ff1: Dict[str, float] = {}
        per_class_f1: Dict[str, List[float]] = {}
        for key in PROGRAM_KEYS:
            num_c = len(VOCAB[key])
            if cls_preds[key]:
                r_arr = np.concatenate(refs[key])
                c_arr = np.concatenate(cls_preds[key])
                s_arr = np.concatenate(state_preds[key])
                p_arr = np.concatenate(pose_preds[key])
                f_arr = np.concatenate(finger_preds[key])
                per_factor_f1[key] = _macro_f1(c_arr, r_arr, num_classes=num_c)
                per_factor_sf1[key] = _macro_f1(s_arr, r_arr, num_classes=num_c)
                per_factor_posef1[key] = _macro_f1(p_arr, r_arr, num_classes=num_c)
                per_factor_ff1[key] = _macro_f1(f_arr, r_arr, num_classes=num_c)
                per_class_f1[key] = []
                for c in range(num_c):
                    tp = int(((c_arr == c) & (r_arr == c)).sum())
                    fp = int(((c_arr == c) & (r_arr != c)).sum())
                    fn = int(((c_arr != c) & (r_arr == c)).sum())
                    prec = tp / max(tp + fp, 1)
                    rec = tp / max(tp + fn, 1)
                    per_class_f1[key].append(
                        0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
                    )
            else:
                per_factor_f1[key] = 0.0
                per_factor_sf1[key] = 0.0
                per_factor_posef1[key] = 0.0
                per_factor_ff1[key] = 0.0
                per_class_f1[key] = [0.0] * num_c

        def _mean_excluded(d):
            vals = [v for k, v in d.items() if k not in self.mean_f1_exclude]
            if not vals:
                vals = list(d.values())
            return float(sum(vals) / max(len(vals), 1))

        mean_f1 = _mean_excluded(per_factor_f1)
        mean_sf1 = _mean_excluded(per_factor_sf1)
        mean_posef1 = _mean_excluded(per_factor_posef1)
        mean_ff1 = _mean_excluded(per_factor_ff1)

        legacy_per_factor_ff1: Dict[str, float] = {}
        for key in legacy_keys:
            if legacy_finger_preds[key]:
                pred = np.concatenate(legacy_finger_preds[key])
                ref = np.concatenate(legacy_refs[key])
                legacy_per_factor_ff1[key] = _macro_f1(pred, ref, num_classes=len(VOCAB[key]))
            else:
                legacy_per_factor_ff1[key] = 0.0
        legacy_mean_ff1 = float(sum(legacy_per_factor_ff1.values()) / max(len(legacy_per_factor_ff1), 1))

        per_state_mae = (state_abs_sum / max(state_count, 1)).tolist()
        state_mae_overall = float(sum(per_state_mae) / max(len(per_state_mae), 1))
        pose_mae = pose_abs_sum / max(pose_el_count, 1)
        finger_mae = finger_abs_sum / max(finger_el_count, 1)
        few_shot_f1 = mean_f1
        few_shot_per_factor = dict(per_factor_f1)
        few_shot_support_n = 0
        few_shot_query_n = n_samples
        if self.few_shot_eval_support > 0 and n_samples > 0:
            try:
                refs_np = {k: np.concatenate(refs[k]) for k in PROGRAM_KEYS}
                logits_np = {k: np.concatenate(logits_for_cal[k], axis=0) for k in PROGRAM_KEYS}
                emb_np = {
                    k: (np.concatenate(embeddings_for_cal[k], axis=0) if embeddings_for_cal[k] else np.zeros((0, 0), dtype=np.float32))
                    for k in PROGRAM_KEYS
                }
                domain_np = np.concatenate(domain_groups, axis=0)
                session_np = np.concatenate(session_groups, axis=0)
                few_shot_f1, few_shot_per_factor, few_shot_support_n, few_shot_query_n = _few_shot_local_prototype_f1(
                    logits_np,
                    emb_np,
                    refs_np,
                    domain_np,
                    session_np,
                    support_size=self.few_shot_eval_support,
                    seed=int(self.cfg.get("training", {}).get("seed", 42)),
                )
            except Exception as exc:
                if self.rank == 0:
                    print(f"  [WARN] few-shot validation failed on {split_name}: {exc}")

        return {
            "mean_f1": mean_f1,
            "zero_shot_mean_f1": mean_f1,
            "few_shot_f1": few_shot_f1,
            "few_shot_support": int(self.few_shot_eval_support),
            "few_shot_support_n": int(few_shot_support_n),
            "few_shot_query_n": int(few_shot_query_n),
            "few_shot_per_factor_f1": few_shot_per_factor,
            "per_factor_f1": per_factor_f1,
            "mean_sf1": mean_sf1,
            "per_factor_sf1": per_factor_sf1,
            "mean_posef1": mean_posef1,
            "per_factor_posef1": per_factor_posef1,
            "mean_ff1": mean_ff1,
            "per_factor_ff1": per_factor_ff1,
            "per_class_f1": per_class_f1,
            "scalar_mae": state_mae_overall,
            "intent_state_mae": state_mae_overall,
            "per_scalar_mae": per_state_mae,
            "legacy_mean_ff1": legacy_mean_ff1,
            "legacy_per_factor_ff1": legacy_per_factor_ff1,
            "pose_mae": pose_mae,
            "finger_mae": finger_mae,
            "n_samples": n_samples,
        }

    # ------------------------------------------------------------------ run
    def _metrics_are_finite(self, metrics: Mapping[str, Any]) -> bool:
        for key in ("loss", "lr"):
            val = metrics.get(key)
            if val is None:
                continue
            if not math.isfinite(float(val)):
                return False
        return True

    def _write_history(self):
        if self.rank != 0:
            return
        history_path = os.path.join(self.save_dir, "history.json")
        with open(history_path, "w") as fp:
            json.dump(self.history, fp, indent=2)

    def _eval_all_splits(self) -> tuple[Dict[str, Any], float, float, float]:
        all_eval = {
            name: self._eval_split(loader, name, max_batches=self.max_eval_batches)
            for name, loader in self.val_loaders.items()
        }
        mean_f1_vals = [m["mean_f1"] for m in all_eval.values() if m["n_samples"] > 0]
        few_vals = [m.get("few_shot_f1", m["mean_f1"]) for m in all_eval.values() if m["n_samples"] > 0]
        avg_zero = float(sum(mean_f1_vals) / max(len(mean_f1_vals), 1))
        avg_few = float(sum(few_vals) / max(len(few_vals), 1))
        denom = max(self.checkpoint_zero_weight + self.checkpoint_few_weight, 1e-8)
        avg_score = float(
            (self.checkpoint_zero_weight * avg_zero + self.checkpoint_few_weight * avg_few) / denom
        )
        if self.eval_train_batches > 0:
            all_eval["train_capped"] = self._eval_split(
                self.train_loader,
                "train_capped",
                max_batches=self.eval_train_batches,
            )
        return all_eval, avg_score, avg_zero, avg_few

    @staticmethod
    def _print_eval_table(epoch: int, label: str, all_eval: Mapping[str, Any], avg_f1: float):
        print(f"\n  Eval (epoch {epoch})  [{label}]")
        header = (
            f"  {'Split':<26s} {'F1':>6s} {'Few':>6s}  "
            + " ".join(f"{k[:4]:>5s}" for k in PROGRAM_KEYS)
            + "   poseF1   fF1   sF1  pMAE  fMAE  sMAE"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))
        for name, m in all_eval.items():
            pf = m["per_factor_f1"]
            row = (
                f"  {name:<26s} {m['mean_f1']:.3f} {m.get('few_shot_f1', m['mean_f1']):.3f}  "
                + " ".join(f"{pf[k]:.3f}" for k in PROGRAM_KEYS)
                + f"   {m.get('mean_posef1', 0.0):.3f}  "
                f"{m.get('mean_ff1', 0.0):.3f}  "
                f"{m.get('mean_sf1', 0.0):.3f}  "
                f"{m.get('pose_mae', 0.0):.3f}  "
                f"{m.get('finger_mae', 0.0):.3f}  "
                f"{m.get('scalar_mae', 0.0):.3f}"
            )
            print(row)
        print(f"  {'Checkpoint score':<26s} {avg_f1:.3f}\n")

    def run(self):
        if self.rank == 0:
            counts = self.raw_model.param_count() if hasattr(self.raw_model, "param_count") else {}
            print(f"\n{'='*62}")
            model_name = (
                "hierarchical metric EMG intent model"
                if hasattr(self.raw_model, "num_hier_intent_targets")
                else "EMG intent model"
            )
            print(f"  Training: {model_name} (v7 path)")
            print(f"  Device         : {self.device}")
            print(f"  AMP            : {self.use_amp} ({self.amp_dtype})")
            print(f"  Epochs         : {self.start_epoch} -> {self.epochs}")
            print(f"  Loss weights   : pose={self.pose_loss_weight:.2f}  vel={self.vel_loss_weight:.2f}  "
                  f"finger={self.finger_loss_weight:.2f}  fvel={self.finger_vel_loss_weight:.2f}  "
                  f"cls={self.cls_loss_weight:.2f}  reg={self.reg_loss_weight:.2f}  "
                  f"margin={self.margin_loss_weight:.2f}")
            if any(v > 0 for v in (
                self.contrastive_weight, self.supervised_contrastive_weight,
                self.domain_adversarial_weight, self.temporal_consistency_weight,
                self.group_dro_weight,
            )):
                print(
                    f"  Seq objectives : nce={self.contrastive_weight:.2f}  "
                    f"supcon={self.supervised_contrastive_weight:.2f}  "
                    f"domain={self.domain_adversarial_weight:.2f}  "
                    f"temp={self.temporal_consistency_weight:.2f}  "
                    f"gDRO={self.group_dro_weight:.2f}"
                )
            if self.representation_warmup_epochs > 0:
                print(
                    f"  Warmup schedule: epochs<= {self.representation_warmup_epochs}  "
                    f"cls×{self.warmup_cls_multiplier:.2f}  "
                    f"aux×{self.warmup_aux_multiplier:.2f}  "
                    f"reg×{self.warmup_reg_multiplier:.2f}"
                )
            if self.finetune_start_epoch > 0:
                print(
                    f"  Finetune sched.: epochs>= {self.finetune_start_epoch}  "
                    f"cls×{self.finetune_cls_multiplier:.2f}  "
                    f"aux×{self.finetune_aux_multiplier:.2f}  "
                    f"reg×{self.finetune_reg_multiplier:.2f}"
                )
            print(f"  CE blend       : hard={self.hard_ce_weight:.2f}  soft={self.soft_ce_weight:.2f}  "
                  f"label_smoothing={self.hard_label_smoothing:.3f}  focal_gamma={self.focal_gamma:.2f}")
            eval_mode = "raw+EMA best-of-two" if self.eval_raw_and_ema else (
                "EMA only" if self.use_ema else "raw only"
            )
            print(f"  Eval weights   : {eval_mode}")
            if self.few_shot_eval_support > 0:
                print(
                    f"  Checkpoint score: {self.checkpoint_zero_weight:.2f}*zero "
                    f"+ {self.checkpoint_few_weight:.2f}*few-shot@{self.few_shot_eval_support}"
                )
            if self.eval_train_batches > 0:
                print(f"  Train eval     : capped diagnostic, {self.eval_train_batches} batches (not checkpoint metric)")
            if self.abort_below_f1_epoch > 0 and self.abort_below_f1 > 0:
                print(
                    f"  Abort gate     : stop if held-out avg F1 < {self.abort_below_f1:.3f} "
                    f"at/after epoch {self.abort_below_f1_epoch}"
                )
            print(f"  Huber deltas   : pose={self.pose_huber_delta}  vel={self.vel_huber_delta}  "
                  f"scalar={self.huber_delta}")
            print(f"  Class balance  : {self.class_balance_mode} clip {self.class_weight_clip}")
            if self.mean_f1_exclude:
                print(f"  mean_F1 excludes : {sorted(self.mean_f1_exclude)}")
            if counts:
                print(f"  Parameters     : {counts.get('total', 0):,} total "
                      f"(enc={counts.get('encoder', 0):,}, "
                      f"head={counts.get('intent_head', 0):,}, "
                      f"pose={counts.get('pose_decoder', 0):,})")
            print(f"  Train steps    : {self.train_batches_per_epoch} / epoch / GPU"
                  + (f" (capped from {len(self.train_loader)})" if self.max_train_batches_per_epoch > 0 else ""))
            print(f"  Val splits     : {list(self.val_loaders.keys())}")
            print(f"  Save dir       : {self.save_dir}")
            print(f"{'='*62}\n")

        # Fit class-balance weights from one pass over the train loader.
        if not self._class_weights_learned:
            if self.rank == 0:
                print("  Fitting class-balance weights from training labels ...")
            self._fit_class_weights()

        for epoch in range(self.start_epoch, self.epochs + 1):
            self.current_epoch = epoch
            if self.train_sampler is not None and hasattr(self.train_sampler, "set_epoch"):
                self.train_sampler.set_epoch(epoch)

            metrics = self._train_epoch(epoch)
            self.history.append(metrics)
            epoch_finite = self._metrics_are_finite(metrics)
            should_stop = bool(metrics.get("unstable", False)) or not epoch_finite

            if self.rank == 0:
                skip_txt = (
                    f"  skipped={metrics['skipped_nonfinite']}({metrics['nonfinite_reason']})"
                    if metrics.get("skipped_nonfinite", 0) > 0 else ""
                )
                print(
                    f"Epoch {epoch:3d}/{self.epochs}  "
                    f"loss={metrics['loss']:.4f}  "
                    f"pose={metrics['pose_loss']:.4f}  vel={metrics['vel_loss']:.4f}  "
                    f"finger={metrics['finger_loss']:.4f}  fvel={metrics['finger_vel_loss']:.4f}  "
                    f"cls={metrics['cls_loss']:.4f}  "
                    f"(h={metrics.get('cls_hard_loss', 0.0):.4f},s={metrics.get('cls_soft_loss', 0.0):.4f})  "
                    f"reg={metrics['reg_loss']:.4f}  "
                    f"margin={metrics['margin_loss']:.4f}  "
                    f"nce={metrics.get('contrastive_loss', 0.0):.4f}  "
                    f"dom={metrics.get('domain_loss', 0.0):.4f}/{metrics.get('domain_lambda', 0.0):.2f}  "
                    f"tmp={metrics.get('temporal_loss', 0.0):.4f}  "
                    f"lr={metrics['lr']:.2e}  "
                    f"gmean={metrics['grad_norm_mean']:.2f}  gmax={metrics['grad_norm_max']:.2f}  "
                    f"({metrics['time_s']:.0f}s){skip_txt}"
                )
                if should_stop:
                    print("  Stopping: unstable/non-finite training metrics.")

            do_eval = (
                not should_stop
                and epoch >= self.eval_start_epoch
                and epoch % self.eval_every == 0
                and self.rank == 0
            )
            if do_eval:
                raw_eval = None
                raw_avg_score = None
                raw_avg_zero = None
                raw_avg_few = None
                if self.eval_raw_and_ema or not self.use_ema:
                    raw_eval, raw_avg_score, raw_avg_zero, raw_avg_few = self._eval_all_splits()
                    self._print_eval_table(epoch, "raw", raw_eval, raw_avg_score)

                ema_eval = None
                ema_avg_score = None
                ema_avg_zero = None
                ema_avg_few = None
                swapped_ema = False
                try:
                    if self.use_ema:
                        swapped_ema = self._swap_in_ema_weights()
                        ema_eval, ema_avg_score, ema_avg_zero, ema_avg_few = self._eval_all_splits()
                        self._print_eval_table(epoch, "EMA", ema_eval, ema_avg_score)
                finally:
                    if swapped_ema:
                        self._restore_from_ema()

                selected_mode = "raw"
                all_eval = raw_eval
                avg_score = raw_avg_score
                avg_zero = raw_avg_zero
                avg_few = raw_avg_few
                if all_eval is None or avg_score is None:
                    selected_mode = "ema"
                    all_eval = ema_eval
                    avg_score = ema_avg_score
                    avg_zero = ema_avg_zero
                    avg_few = ema_avg_few
                if (
                    raw_avg_score is not None
                    and ema_eval is not None
                    and ema_avg_score is not None
                    and ema_avg_score >= raw_avg_score
                ):
                    selected_mode = "ema"
                    all_eval = ema_eval
                    avg_score = ema_avg_score
                    avg_zero = ema_avg_zero
                    avg_few = ema_avg_few
                if all_eval is None or avg_score is None:
                    raise RuntimeError("No validation metrics were produced.")
                avg_zero = float(avg_zero if avg_zero is not None else avg_score)
                avg_few = float(avg_few if avg_few is not None else avg_zero)
                print(
                    f"  Selected eval weights: {selected_mode} "
                    f"("
                    + (f"raw_score={raw_avg_score:.3f}" if raw_avg_score is not None else "raw=skipped")
                    + (f", ema_score={ema_avg_score:.3f}" if ema_avg_score is not None else "")
                    + f", zero={avg_zero:.3f}, few={avg_few:.3f}"
                    + ")\n"
                )

                if self.history:
                    self.history[-1]["eval"] = all_eval
                    self.history[-1]["checkpoint_score"] = avg_score
                    self.history[-1]["avg_f1"] = avg_zero
                    self.history[-1]["avg_zero_shot_f1"] = avg_zero
                    self.history[-1]["avg_few_shot_f1"] = avg_few
                    self.history[-1]["selected_weight_mode"] = selected_mode
                    if raw_eval is not None and raw_avg_score is not None:
                        self.history[-1]["checkpoint_score_raw"] = raw_avg_score
                        self.history[-1]["avg_f1_raw"] = raw_avg_zero
                        self.history[-1]["avg_few_shot_f1_raw"] = raw_avg_few
                        self.history[-1]["eval_raw"] = raw_eval
                    if ema_eval is not None and ema_avg_score is not None:
                        self.history[-1]["checkpoint_score_ema"] = ema_avg_score
                        self.history[-1]["avg_f1_ema"] = ema_avg_zero
                        self.history[-1]["avg_few_shot_f1_ema"] = ema_avg_few
                        self.history[-1]["eval_ema"] = ema_eval

                self.last_eval_metrics = {
                    "checkpoint_score": avg_score,
                    "mean_f1": avg_zero,
                    "few_shot_f1": avg_few,
                    "eval_epoch": epoch,
                    "eval_weight_mode": selected_mode,
                    "checkpoint_score_raw": raw_avg_score,
                    "checkpoint_score_ema": ema_avg_score,
                    "mean_f1_raw": raw_avg_zero,
                    "mean_f1_ema": ema_avg_zero,
                    "few_shot_f1_raw": raw_avg_few,
                    "few_shot_f1_ema": ema_avg_few,
                }

                improved = False
                if avg_score > self.best_f1:
                    self.best_f1 = avg_score
                    improved = True
                    self.save_checkpoint(
                        "best_f1", epoch,
                        {"checkpoint_score": avg_score,
                         "mean_f1": avg_zero,
                         "few_shot_f1": avg_few,
                         "weight_mode": selected_mode,
                         "checkpoint_score_raw": raw_avg_score,
                         "checkpoint_score_ema": ema_avg_score,
                         "mean_f1_raw": raw_avg_zero,
                         "mean_f1_ema": ema_avg_zero,
                         "few_shot_f1_raw": raw_avg_few,
                         "few_shot_f1_ema": ema_avg_few,
                         **{f"{sn}_f1": m["mean_f1"] for sn, m in all_eval.items()}},
                    )
                if self.save_best_zero_shot and avg_zero > self.best_zero_f1:
                    self.best_zero_f1 = avg_zero
                    self.save_checkpoint(
                        "best_zero_shot", epoch,
                        {"checkpoint_score": avg_score,
                         "mean_f1": avg_zero,
                         "few_shot_f1": avg_few,
                         "weight_mode": selected_mode,
                         "zero_shot_checkpoint": True},
                    )

                eval_path = os.path.join(self.save_dir, "eval_results.json")
                with open(eval_path, "w") as fp:
                    json.dump(
                        {"epoch": epoch,
                         "checkpoint_score": avg_score,
                         "avg_f1": avg_zero,
                         "avg_zero_shot_f1": avg_zero,
                         "avg_few_shot_f1": avg_few,
                         "selected_weight_mode": selected_mode,
                         "checkpoint_score_raw": raw_avg_score,
                         "checkpoint_score_ema": ema_avg_score,
                         "avg_f1_raw": raw_avg_zero,
                         "avg_f1_ema": ema_avg_zero,
                         "avg_few_shot_f1_raw": raw_avg_few,
                         "avg_few_shot_f1_ema": ema_avg_few,
                         "splits": all_eval,
                         "splits_raw": raw_eval,
                         "splits_ema": ema_eval},
                        fp, indent=2,
                    )
                self._write_history()

                if self.patience > 0:
                    if improved:
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        if self.patience_counter >= self.patience:
                            print(f"  Early stopping: no improvement for {self.patience} evals.")
                            should_stop = True

                if (
                    self.abort_below_f1_epoch > 0
                    and self.abort_below_f1 > 0
                    and epoch >= self.abort_below_f1_epoch
                    and avg_score < self.abort_below_f1
                ):
                    print(
                        f"  Early abort: checkpoint score {avg_score:.3f} < "
                        f"{self.abort_below_f1:.3f} at epoch {epoch}. "
                        "This run is not on track; inspect zero/few-shot and per-factor diagnostics."
                    )
                    should_stop = True

            if metrics.get("skipped_nonfinite", 0) > 0 and epoch % self.eval_every == 0:
                self.nonfinite_streak += 1
                if self.rank == 0 and self.nonfinite_streak >= 2:
                    print("  Stopping: non-finite batches on two consecutive evaluated epochs.")
                    should_stop = True
            else:
                self.nonfinite_streak = 0

            if self.world_size > 1:
                flag = torch.tensor([int(should_stop)], device=self.device)
                dist.broadcast(flag, src=0)
                should_stop = bool(flag.item())

            if should_stop:
                break

            if epoch_finite and self.rank == 0:
                latest_metrics = {"epoch": epoch, **metrics, **self.last_eval_metrics}
                self.save_checkpoint("latest", epoch, latest_metrics)
                self._write_history()

        if self.rank == 0:
            history_path = os.path.join(self.save_dir, "history.json")
            self._write_history()
            print(f"\n{'='*62}")
            print("  Training complete.")
            print(f"  Best checkpoint score : {self.best_f1:.3f}")
            print(f"  Best zero-shot F1     : {self.best_zero_f1:.3f}")
            print(f"  Checkpoints       : {self.save_dir}/")
            print(f"  History           : {history_path}")
            print(f"{'='*62}")
