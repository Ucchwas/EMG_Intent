"""Trainer for v5 pose-token distilled semantic action-program decoding."""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from contextlib import nullcontext
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from data.program_intent import (
    HAND_CONTEXTS,
    MOTION_STYLES,
    MOVING_HANDS,
    OBJECT_CONTEXTS,
    PROGRAM_ACTION_TOKEN_COUNT,
    PROGRAM_FAMILIES,
    PROGRAM_TAGS,
    STAGE_NAMES,
    encode_program_label,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from train.program_calibration import calibrated_stage_metrics


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int, class_mask: Optional[np.ndarray] = None) -> float:
    vals: List[float] = []
    classes = range(num_classes)
    if class_mask is not None:
        classes = [i for i in classes if bool(class_mask[i])]
    for c in classes:
        tp = int(((pred == c) & (ref == c)).sum())
        fp = int(((pred == c) & (ref != c)).sum())
        fn = int(((pred != c) & (ref == c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        vals.append(0.0 if prec + rec == 0.0 else 2.0 * prec * rec / (prec + rec))
    return float(np.mean(vals)) if vals else 0.0


def _binary_macro_f1(pred: np.ndarray, ref: np.ndarray, tag_mask: Optional[np.ndarray] = None) -> float:
    if pred.size == 0:
        return 0.0
    mask = np.ones((ref.shape[1],), dtype=bool) if tag_mask is None else np.asarray(tag_mask, dtype=bool)
    vals = []
    for j in range(ref.shape[1]):
        if not bool(mask[j]):
            continue
        p = pred[:, j].astype(bool)
        r = ref[:, j].astype(bool)
        tp = int((p & r).sum())
        fp = int((p & ~r).sum())
        fn = int((~p & r).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        vals.append(0.0 if prec + rec == 0.0 else 2.0 * prec * rec / (prec + rec))
    return float(np.mean(vals)) if vals else 0.0


def _accuracy(pred: np.ndarray, ref: np.ndarray) -> float:
    return float((pred == ref).mean()) if ref.size else 0.0


def _confusion(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> List[List[int]]:
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, r in zip(pred.astype(np.int64), ref.astype(np.int64)):
        if 0 <= r < num_classes and 0 <= p < num_classes:
            mat[r, p] += 1
    return mat.tolist()


_DIAG_BATCH_KEYS = {
    "HANDSHAPE": "program_aux_handshape_label",
    "FINGERS": "program_aux_fingers_label",
    "MOTION": "program_aux_motion_label",
    "ACTIVITY": "program_aux_activity_label",
}


def _aggregate_sessions(pack: Mapping[str, Any]) -> Dict[str, Any]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, sid in enumerate(pack["session_id"]):
        groups[str(sid)].append(i)
    out: Dict[str, Any] = {
        "session_id": [],
        "family_logits": [],
        "tag_logits": [],
        "hand_context_logits": [],
        "motion_style_logits": [],
        "object_context_logits": [],
        "moving_hand_logits": [],
        "stage_logits": [],
        "stage_emb": [],
        "clip_stage_emb_mean": [],
        "clip_stage_emb_std": [],
        "clip_stage_emb_attn": [],
        "action_token_hist": [],
        "action_token_soft_ref_hist": [],
        "family": [],
        "tags": [],
        "hand_context": [],
        "motion_style": [],
        "object_context": [],
        "moving_hand": [],
        "stage": [],
        "stage_seen": [],
    }
    for sid, idxs in groups.items():
        idx = np.asarray(idxs, dtype=np.int64)
        out["session_id"].append(sid)
        for key in (
            "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
            "object_context_logits", "moving_hand_logits", "stage_logits", "stage_emb",
            "clip_stage_emb_mean", "clip_stage_emb_std", "clip_stage_emb_attn",
            "action_token_hist", "action_token_soft_ref_hist"
        ):
            if key not in pack:
                continue
            out[key].append(np.asarray(pack[key])[idx].mean(axis=0))
        for key in ("family", "hand_context", "motion_style", "object_context", "moving_hand", "stage"):
            if key not in pack:
                continue
            vals = np.asarray(pack[key])[idx].astype(np.int64)
            out[key].append(int(np.bincount(vals).argmax()))
        out["tags"].append((np.asarray(pack["tags"])[idx].mean(axis=0) >= 0.5).astype(np.float32))
        out["stage_seen"].append(bool(np.asarray(pack["stage_seen"])[idx].max()))
    for key in (
        "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
        "object_context_logits", "moving_hand_logits", "stage_logits", "stage_emb",
        "clip_stage_emb_mean", "clip_stage_emb_std", "clip_stage_emb_attn",
        "action_token_hist", "action_token_soft_ref_hist", "tags"
    ):
        out[key] = np.stack(out[key], axis=0) if out[key] else np.zeros((0,), dtype=np.float32)
    for key in ("family", "hand_context", "motion_style", "object_context", "moving_hand", "stage"):
        out[key] = np.asarray(out[key], dtype=np.int64)
    out["stage_seen"] = np.asarray(out["stage_seen"], dtype=bool)
    return out


def _safe_l2_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _softmax_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-8)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _semantic_feature_matrix(pack: Mapping[str, Any]) -> Optional[np.ndarray]:
    """Human-program ontology probabilities used by the ridge few-shot decoder."""
    pieces = []
    n = None
    for key in (
        "family_logits",
        "hand_context_logits",
        "motion_style_logits",
        "object_context_logits",
        "moving_hand_logits",
    ):
        if key not in pack:
            continue
        arr = np.asarray(pack[key], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        n = arr.shape[0] if n is None else n
        if arr.shape[0] == n:
            pieces.append(_softmax_np(arr))
    if "tag_logits" in pack:
        arr = np.asarray(pack["tag_logits"], dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] > 0:
            n = arr.shape[0] if n is None else n
            if arr.shape[0] == n:
                pieces.append(_sigmoid_np(arr))
    if not pieces:
        return None
    return np.concatenate(pieces, axis=1).astype(np.float32)


def _fewshot_feature_views(
    stage_emb: np.ndarray,
    action_hist: Optional[np.ndarray],
    hist_weight: float,
    semantic_feat: Optional[np.ndarray] = None,
    semantic_weight: float = 1.0,
    clip_stage_emb_mean: Optional[np.ndarray] = None,
    clip_stage_emb_std: Optional[np.ndarray] = None,
    clip_stage_emb_attn: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[np.ndarray, Optional[List[int]]]]:
    """Return evaluation views for calibrated stage ID."""
    base = np.asarray(stage_emb, dtype=np.float32)
    views: Dict[str, Tuple[np.ndarray, Optional[List[int]]]] = {"embedding": (base, None)}
    parts = [_safe_l2_rows(base)]
    dims = [int(base.shape[1])]
    hist = np.asarray(action_hist, dtype=np.float32) if action_hist is not None else None
    if hist is not None and hist.ndim == 2 and hist.shape[0] == base.shape[0] and hist.shape[1] > 0:
        hist = np.clip(hist, 0.0, None)
        hist = hist / np.maximum(hist.sum(axis=1, keepdims=True), 1e-8)
        hist_feat = float(hist_weight) * _safe_l2_rows(hist)
        views["token_hist"] = (hist_feat, None)
        views["embedding_token_hist"] = (
            np.concatenate([_safe_l2_rows(base), hist_feat], axis=1).astype(np.float32),
            [int(base.shape[1]), int(hist_feat.shape[1])],
        )
        parts.append(hist_feat)
        dims.append(int(hist_feat.shape[1]))
    else:
        views["embedding_token_hist"] = (base, None)
    rich_parts = [_safe_l2_rows(base)]
    rich_dims = [int(base.shape[1])]
    for rich_name, rich_arr in (
        ("clip_mean", clip_stage_emb_mean),
        ("clip_std", clip_stage_emb_std),
        ("clip_attn", clip_stage_emb_attn),
    ):
        arr = np.asarray(rich_arr, dtype=np.float32) if rich_arr is not None else None
        if arr is not None and arr.ndim == 2 and arr.shape[0] == base.shape[0] and arr.shape[1] > 0:
            feat = _safe_l2_rows(arr)
            views[f"session_{rich_name}"] = (feat, None)
            rich_parts.append(feat)
            rich_dims.append(int(feat.shape[1]))
    if len(rich_parts) > 1:
        rich = np.concatenate(rich_parts, axis=1).astype(np.float32)
        views["rich_embedding"] = (rich, rich_dims)
        if hist is not None and hist.ndim == 2 and hist.shape[0] == base.shape[0] and hist.shape[1] > 0:
            rich_hist_parts = list(rich_parts) + [hist_feat]
            rich_hist_dims = list(rich_dims) + [int(hist_feat.shape[1])]
            views["rich_embedding_token_hist"] = (
                np.concatenate(rich_hist_parts, axis=1).astype(np.float32),
                rich_hist_dims,
            )
    sem = np.asarray(semantic_feat, dtype=np.float32) if semantic_feat is not None else None
    if sem is not None and sem.ndim == 2 and sem.shape[0] == base.shape[0] and sem.shape[1] > 0:
        sem_feat = float(semantic_weight) * _safe_l2_rows(sem)
        views["semantic_logits"] = (sem_feat, None)
        views["embedding_semantic"] = (
            np.concatenate([_safe_l2_rows(base), sem_feat], axis=1).astype(np.float32),
            [int(base.shape[1]), int(sem_feat.shape[1])],
        )
        parts.append(sem_feat)
        dims.append(int(sem_feat.shape[1]))
        if "rich_embedding_token_hist" in views:
            rich_hist, rich_hist_dims = views["rich_embedding_token_hist"]
            views["rich_embedding_token_hist_semantic"] = (
                np.concatenate([rich_hist, sem_feat], axis=1).astype(np.float32),
                list(rich_hist_dims or []) + [int(sem_feat.shape[1])],
            )
        elif "rich_embedding" in views:
            rich, rich_dims = views["rich_embedding"]
            views["rich_embedding_semantic"] = (
                np.concatenate([rich, sem_feat], axis=1).astype(np.float32),
                list(rich_dims or []) + [int(sem_feat.shape[1])],
            )
    if len(parts) > 1:
        views["embedding_token_hist_semantic"] = (np.concatenate(parts, axis=1).astype(np.float32), dims)
    else:
        views["embedding_token_hist_semantic"] = (base, None)
    return views


def _support_query_by_stage(stage: np.ndarray, session: Sequence[str], support_size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    session = np.asarray(session)
    classes = [int(c) for c in np.unique(stage) if int(np.sum(stage == c)) >= 2]
    support_budget = max(int(support_size), 0)
    per_class_budget = {cls: 0 for cls in classes}
    if support_budget > 0 and classes:
        order = np.asarray(classes, dtype=np.int64)
        rng.shuffle(order)
        if support_budget >= len(classes):
            base = support_budget // len(classes)
            rem = support_budget % len(classes)
            for j, cls in enumerate(order.tolist()):
                per_class_budget[int(cls)] = base + (1 if j < rem else 0)
        else:
            for cls in order[:support_budget].tolist():
                per_class_budget[int(cls)] = 1

    support_parts: List[np.ndarray] = []
    query_parts: List[np.ndarray] = []
    for cls in classes:
        idx = np.flatnonzero(stage == cls)
        desired = int(per_class_budget.get(int(cls), 0))
        if desired <= 0:
            query_parts.append(idx.astype(np.int64))
            continue
        uniq_sess = np.unique(session[idx])
        if uniq_sess.size >= 2:
            rng.shuffle(uniq_sess)
            support_sessions: List[str] = []
            support_pool: List[np.ndarray] = []
            for sid in uniq_sess[:-1]:  # reserve at least one full session for query
                sidx = idx[session[idx] == sid]
                support_sessions.append(str(sid))
                support_pool.append(sidx)
                if sum(x.size for x in support_pool) >= desired:
                    break
            sup_pool = np.concatenate(support_pool) if support_pool else np.zeros((0,), dtype=np.int64)
            if sup_pool.size > desired:
                sup = rng.choice(sup_pool, size=desired, replace=False).astype(np.int64)
            else:
                sup = sup_pool.astype(np.int64)
            support_session_set = set(support_sessions)
            qry = idx[np.asarray([str(sid) not in support_session_set for sid in session[idx]], dtype=bool)]
        else:
            order = idx.copy()
            rng.shuffle(order)
            n = min(desired, max(order.size // 2, 1))
            sup, qry = order[:n], order[n:]
        if sup.size and qry.size:
            support_parts.append(sup.astype(np.int64))
            query_parts.append(qry.astype(np.int64))
        elif qry.size:
            query_parts.append(qry.astype(np.int64))
    return (
        np.concatenate(support_parts) if support_parts else np.zeros((0,), dtype=np.int64),
        np.concatenate(query_parts) if query_parts else np.zeros((0,), dtype=np.int64),
    )


def _support_query_by_stage_sessions_per_class(
    stage: np.ndarray,
    session: Sequence[str],
    support_sessions_per_class: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Session-disjoint few-shot split with K support sessions per class."""
    rng = np.random.default_rng(seed)
    stage = np.asarray(stage, dtype=np.int64)
    session = np.asarray(session)
    support_parts: List[np.ndarray] = []
    query_parts: List[np.ndarray] = []
    k = max(int(support_sessions_per_class), 0)
    for cls in [int(c) for c in np.unique(stage)]:
        idx = np.flatnonzero(stage == cls)
        if idx.size < 2:
            continue
        uniq_sess = np.unique(session[idx])
        if uniq_sess.size < 2 or k <= 0:
            query_parts.append(idx.astype(np.int64))
            continue
        rng.shuffle(uniq_sess)
        n_support_sessions = min(k, max(int(uniq_sess.size) - 1, 1))
        support_sessions = set(str(s) for s in uniq_sess[:n_support_sessions])
        mask = np.asarray([str(s) in support_sessions for s in session[idx]], dtype=bool)
        sup = idx[mask]
        qry = idx[~mask]
        if sup.size and qry.size:
            support_parts.append(sup.astype(np.int64))
            query_parts.append(qry.astype(np.int64))
        elif qry.size:
            query_parts.append(qry.astype(np.int64))
    return (
        np.concatenate(support_parts) if support_parts else np.zeros((0,), dtype=np.int64),
        np.concatenate(query_parts) if query_parts else np.zeros((0,), dtype=np.int64),
    )


def _prototype_stage_f1(
    emb: np.ndarray,
    stage: np.ndarray,
    sessions: Sequence[str],
    support_size: int,
    seed: int,
    support_mode: str = "sessions_per_class",
    stage_logits: Optional[np.ndarray] = None,
    semantic_prototypes: Optional[np.ndarray] = None,
    adapter_cfg: Optional[Mapping[str, Any]] = None,
    feature_blocks: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    if str(support_mode).lower() in {"session", "sessions", "sessions_per_class"}:
        support, query = _support_query_by_stage_sessions_per_class(stage, sessions, support_size, seed)
    else:
        support, query = _support_query_by_stage(stage, sessions, support_size, seed)
    cfg = dict(adapter_cfg or {})
    return calibrated_stage_metrics(
        emb,
        stage,
        support,
        query,
        stage_logits=stage_logits,
        semantic_prototypes=semantic_prototypes,
        num_classes=len(STAGE_NAMES),
        feature_blocks=feature_blocks,
        **cfg,
    )


def _fewshot_stage_summary(
    emb: np.ndarray,
    stage: np.ndarray,
    sessions: Sequence[str],
    support_size: int,
    seeds: Sequence[int],
    support_mode: str = "sessions_per_class",
    stage_logits: Optional[np.ndarray] = None,
    semantic_prototypes: Optional[np.ndarray] = None,
    adapter_cfg: Optional[Mapping[str, Any]] = None,
    feature_blocks: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    runs = [
        _prototype_stage_f1(
            emb,
            stage,
            sessions,
            support_size,
            int(seed),
            support_mode=support_mode,
            stage_logits=stage_logits,
            semantic_prototypes=semantic_prototypes,
            adapter_cfg=adapter_cfg,
            feature_blocks=feature_blocks,
        )
        for seed in seeds
    ]
    if not runs:
        return {"stage_macro_f1": 0.0, "stage_macro_f1_std": 0.0, "runs": []}
    numeric_keys = sorted({
        key for run in runs for key, value in run.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    })
    out: Dict[str, Any] = {"runs": runs}
    for key in numeric_keys:
        vals = np.asarray([float(run.get(key, 0.0)) for run in runs], dtype=np.float64)
        out[key] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std(ddof=0))
    out["support_mode"] = str(support_mode)
    out["support_size"] = int(support_size)
    out["num_resamples"] = int(len(runs))
    return out


class ProgramTrainer:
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
        self._barrier_device_ids = None
        if self.world_size > 1 and torch.device(device).type == "cuda":
            index = torch.device(device).index
            if index is not None:
                self._barrier_device_ids = [int(index)]
        self.train_sampler = train_sampler
        train_cfg = dict(cfg.get("training", {}))
        eval_cfg = dict(cfg.get("eval", {}))
        data_cfg = dict(cfg.get("data", {}))

        self.epochs = int(train_cfg.get("epochs", 40))
        self.start_epoch = 1
        self.save_dir = str(train_cfg.get("save_dir", "checkpoints/intent_v7"))
        os.makedirs(self.save_dir, exist_ok=True)
        self.batch_log_every = int(train_cfg.get("log_every_steps", 100))
        self.max_train_batches = int(train_cfg.get("max_train_batches_per_epoch", 0))
        self.eval_every = int(train_cfg.get("eval_every_epoch", 1))
        self.eval_start_epoch = int(train_cfg.get("eval_start_epoch", 1))
        self.max_eval_batches = int(train_cfg.get("max_eval_batches", 0))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.seed = int(train_cfg.get("seed", 42))
        self.action_token_count = int(data_cfg.get("program_action_token_count", PROGRAM_ACTION_TOKEN_COUNT))
        self.support_sizes = [int(x) for x in eval_cfg.get("support_sizes", [0, 1, 2, 4, 8, 16])]
        self.fewshot_seed_count = max(int(eval_cfg.get("fewshot_seeds", 10)), 1)
        self.fewshot_support_mode = str(eval_cfg.get("support_mode", "sessions_per_class"))
        self.fewshot_seeds = [self.seed + 1009 * i for i in range(self.fewshot_seed_count)]

        self.family_loss_weight = float(train_cfg.get("program_family_loss_weight", 1.0))
        self.tag_loss_weight = float(train_cfg.get("program_tag_loss_weight", 1.0))
        self.moving_loss_weight = float(train_cfg.get("moving_hand_loss_weight", 0.4))
        self.hand_context_loss_weight = float(train_cfg.get("hand_context_loss_weight", 0.35))
        self.motion_style_loss_weight = float(train_cfg.get("motion_style_loss_weight", 0.35))
        self.object_context_loss_weight = float(train_cfg.get("object_context_loss_weight", 0.25))
        self.stage_loss_weight = float(train_cfg.get("program_stage_loss_weight", 1.25))
        self.prototype_loss_weight = float(train_cfg.get("program_prototype_loss_weight", 0.25))
        self.semantic_proto_loss_weight = float(train_cfg.get("program_semantic_proto_loss_weight", 0.50))
        self.adapter_loss_weight = float(train_cfg.get("program_adapter_loss_weight", 0.35))
        self.adapter_temperature = float(train_cfg.get("program_adapter_temperature", train_cfg.get("prototype_temperature", 0.12)))
        self.adapter_ridge_alpha = float(train_cfg.get("program_adapter_ridge_alpha", 1.0))
        self.adapter_raw_weight = float(train_cfg.get("program_adapter_raw_weight", 0.10))
        self.adapter_prototype_weight = float(train_cfg.get("program_adapter_prototype_weight", 0.45))
        self.adapter_ridge_weight = float(train_cfg.get("program_adapter_ridge_weight", 0.25))
        self.adapter_semantic_weight = float(train_cfg.get("program_adapter_semantic_weight", 0.20))
        self.adapter_transductive_steps = int(train_cfg.get("program_adapter_transductive_steps", 3))
        self.adapter_transductive_query_weight = float(train_cfg.get("program_adapter_transductive_query_weight", 0.25))
        self.teacher_loss_weight = float(train_cfg.get("program_teacher_loss_weight", 0.75))
        self.teacher_metric_loss_weight = float(train_cfg.get("program_teacher_metric_loss_weight", 0.35))
        self.teacher_pretrain_epochs = int(train_cfg.get("program_pose_teacher_epochs", 0))
        self.teacher_pretrain_lr = float(train_cfg.get("program_pose_teacher_learning_rate", train_cfg.get("learning_rate", 2e-4)))
        self.teacher_checkpoint_path = str(train_cfg.get(
            "program_pose_teacher_checkpoint",
            os.path.join(self.save_dir, "pose_teacher_best.pt"),
        ))
        self.rebuild_pose_teacher = bool(train_cfg.get("program_rebuild_pose_teacher", True))
        self.freeze_pose_teacher_for_student = bool(train_cfg.get("program_freeze_pose_teacher", True))
        self.enable_teacher_gates = bool(train_cfg.get("program_teacher_enable_gates", True))
        self.teacher_score_support = int(train_cfg.get("program_teacher_score_support", 32))
        self.min_teacher_hstage_ridge_f1 = float(train_cfg.get("min_teacher_hstage_ridge_f1", 0.70))
        self.min_teacher_huser_stage_ridge_f1 = float(train_cfg.get("min_teacher_huser_stage_ridge_f1", 0.72))
        self.distill_logit_weight = float(train_cfg.get("program_distill_logit_weight", 0.50))
        self.distill_embedding_weight = float(train_cfg.get("program_distill_embedding_weight", 0.50))
        self.distill_contrastive_weight = float(train_cfg.get("program_distill_contrastive_weight", 0.25))
        self.relational_distill_weight = float(train_cfg.get("program_relational_distill_weight", 0.0))
        self.relational_temperature = float(train_cfg.get("program_relational_temperature", train_cfg.get("prototype_temperature", 0.10)))
        self.action_token_loss_weight = float(train_cfg.get("program_action_token_loss_weight", 0.75))
        self.action_token_hard_weight = float(train_cfg.get("program_action_token_hard_weight", 0.25))
        self.action_token_soft_weight = float(train_cfg.get("program_action_token_soft_weight", 0.75))
        self.action_token_distill_weight = float(train_cfg.get("program_action_token_distill_weight", 0.35))
        self.action_hist_loss_weight = float(train_cfg.get("program_action_hist_loss_weight", 0.35))
        self.action_hist_distill_weight = float(train_cfg.get("program_action_hist_distill_weight", 0.20))
        self.action_hist_contrastive_weight = float(train_cfg.get("program_action_hist_contrastive_weight", 0.20))
        self.action_embedding_distill_weight = float(train_cfg.get("program_action_embedding_distill_weight", 0.20))
        self.action_embedding_self_weight = float(train_cfg.get("program_action_embedding_self_weight", 0.05))
        self.action_hist_fewshot_weight = float(train_cfg.get("program_action_hist_fewshot_weight", 1.0))
        self.semantic_fewshot_weight = float(train_cfg.get("program_semantic_fewshot_weight", 0.75))
        self.official_fewshot_view = str(train_cfg.get("program_official_fewshot_view", "embedding_token_hist"))
        self.episodic_loss_weight = float(train_cfg.get("program_episodic_loss_weight", 0.0))
        self.episodic_start_epoch = int(train_cfg.get("program_episodic_start_epoch", 1))
        self.episodic_temperature = float(train_cfg.get("program_episodic_temperature", train_cfg.get("program_adapter_temperature", 0.12)))
        self.episodic_ridge_alpha = float(train_cfg.get("program_episodic_ridge_alpha", train_cfg.get("program_adapter_ridge_alpha", 1.0)))
        self.episodic_support_per_class = int(train_cfg.get("program_episodic_support_per_class", 16))
        self.episodic_min_support = int(train_cfg.get("program_episodic_min_support", 32))
        self.episodic_prototype_weight = float(train_cfg.get("program_episodic_prototype_weight", 0.50))
        self.episodic_ridge_weight = float(train_cfg.get("program_episodic_ridge_weight", 0.50))
        self.action_min_f1_epoch = int(train_cfg.get("program_action_min_f1_epoch", 20))
        self.action_min_f1 = float(train_cfg.get("program_action_min_f1", 0.25))
        self._action_gate_written = False
        self.distill_temperature = float(train_cfg.get("program_distill_temperature", 2.0))
        self.teacher_warmup_epochs = int(train_cfg.get("program_teacher_warmup_epochs", 3))
        self.clip_consistency_loss_weight = float(train_cfg.get("program_clip_consistency_loss_weight", 0.15))
        self.diagnostic_loss_weight = float(train_cfg.get("program_diagnostic_loss_weight", 0.05))
        self.focal_gamma = float(train_cfg.get("program_focal_gamma", 1.5))
        self.prototype_temperature = float(train_cfg.get("prototype_temperature", 0.10))
        self.stage_start_epoch = int(train_cfg.get("program_stage_start_epoch", 4))
        self.stage_ramp_epochs = max(int(train_cfg.get("program_stage_ramp_epochs", 8)), 1)
        self.enable_hard_gates = bool(train_cfg.get("program_enable_hard_gates", False))
        self.hard_gate_epoch = int(train_cfg.get("program_hard_gate_epoch", 10))
        self.min_seen_stage_f1 = float(train_cfg.get("min_seen_stage_f1_epoch10", 0.75))
        self.min_unseen_semantic_f1 = float(train_cfg.get("min_unseen_semantic_f1", 0.65))
        self.min_fewshot_stage_f1 = float(train_cfg.get("min_fewshot_stage_f1", 0.75))
        self.min_user_stage_fewshot_f1 = float(train_cfg.get("min_user_stage_fewshot_f1", 0.65))
        self.min_teacher_huser_stage_f1 = float(train_cfg.get("min_teacher_huser_stage_f1", 0.95))
        self.min_teacher_hstage_fewshot_f1 = float(train_cfg.get("min_teacher_hstage_fewshot_f1", 0.75))
        self.metric_memory_size = max(int(train_cfg.get("program_metric_memory_size", 8192)), 0)
        self.metric_zero_gate_epoch = int(train_cfg.get("program_metric_zero_gate_epoch", 2))
        self.min_metric_loss = float(train_cfg.get("program_min_metric_loss", 1e-6))
        self.enable_metric_zero_gate = bool(train_cfg.get("program_enable_metric_zero_gate", True))
        self.score_support = int(train_cfg.get("few_shot_eval_support_sessions_per_class", train_cfg.get("few_shot_eval_support", 8)))
        self.early_stop_patience = int(train_cfg.get("program_early_stop_patience", train_cfg.get("patience", 0)))
        self.hard_split_stop_epoch = int(train_cfg.get("program_hard_split_stop_epoch", 25))
        self.hard_split_stop_rounds = int(train_cfg.get("program_hard_split_stop_rounds", 2))
        self._bad_eval_count = 0
        self._bad_hard_split_count = 0
        self._best_hstage_ridge_score = -1.0
        self._best_huser_stage_ridge_score = -1.0
        self.adapter_eval_cfg = {
            "temperature": self.adapter_temperature,
            "ridge_alpha": self.adapter_ridge_alpha,
            "raw_weight": self.adapter_raw_weight,
            "prototype_weight": self.adapter_prototype_weight,
            "ridge_weight": self.adapter_ridge_weight,
            "semantic_weight": self.adapter_semantic_weight,
            "transductive_steps": self.adapter_transductive_steps,
            "transductive_query_weight": self.adapter_transductive_query_weight,
        }

        self.use_amp = ("cuda" in str(device)) and torch.cuda.is_available()
        amp_dtype = str(train_cfg.get("amp_dtype", "bfloat16")).lower()
        self.amp_dtype = torch.bfloat16 if amp_dtype in {"bf16", "bfloat16"} else torch.float16
        self.scaler = None if self.amp_dtype is torch.bfloat16 or not self.use_amp else torch.amp.GradScaler("cuda")

        self.lr = float(train_cfg.get("learning_rate", 2e-4))
        self.weight_decay = float(train_cfg.get("weight_decay", 0.05))
        self.warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
        train_batches = len(train_loader)
        if self.max_train_batches > 0:
            train_batches = min(train_batches, self.max_train_batches)
        self.train_batches_per_epoch = max(int(train_batches), 1)
        self.optimizer, self.scheduler = self._build_optimizer_and_scheduler(self.epochs, self.lr)

        self.family_weights = torch.ones(len(PROGRAM_FAMILIES), dtype=torch.float32)
        self.moving_weights = torch.ones(len(MOVING_HANDS), dtype=torch.float32)
        self.hand_context_weights = torch.ones(len(HAND_CONTEXTS), dtype=torch.float32)
        self.motion_style_weights = torch.ones(len(MOTION_STYLES), dtype=torch.float32)
        self.object_context_weights = torch.ones(len(OBJECT_CONTEXTS), dtype=torch.float32)
        self.stage_weights = torch.ones(len(STAGE_NAMES), dtype=torch.float32)
        self.action_token_weights = torch.ones(self.action_token_count, dtype=torch.float32)
        self.tag_pos_weight = torch.ones(len(PROGRAM_TAGS), dtype=torch.float32)
        self.primary_tag_mask = torch.ones(len(PROGRAM_TAGS), dtype=torch.bool)
        self.train_stage_mask = torch.ones(len(STAGE_NAMES), dtype=torch.bool)
        self.metric_memory: Dict[str, Dict[str, Any]] = {}
        self.best_score = -1.0
        self.best_seen_score = -1.0
        self.best_fewshot_ridge_score = -1.0
        self.history: List[Dict[str, Any]] = []
        pretrain_path = train_cfg.get("pretrain_encoder")
        if pretrain_path:
            self._load_pretrained_encoder(str(pretrain_path))

    def _build_optimizer_and_scheduler(self, epochs: int, lr: float):
        teacher_param_ids = set()
        if bool(getattr(self.raw_model, "pose_teacher_frozen", False)) and self.raw_model.pose_teacher is not None:
            teacher_param_ids = {id(p) for p in self.raw_model.pose_teacher.parameters()}
        params = [
            p for p in self.model.parameters()
            if p.requires_grad and id(p) not in teacher_param_ids
        ]
        if not params:
            raise RuntimeError("No trainable parameters found for ProgramTrainer optimizer.")
        optimizer = AdamW(params, lr=float(lr), weight_decay=self.weight_decay)
        total_steps = max(int(epochs) * self.train_batches_per_epoch, 1)
        warmup_steps = max(int(total_steps * self.warmup_ratio), 1)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps),
                CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=float(lr) * 0.05),
            ],
            milestones=[warmup_steps],
        )
        return optimizer, scheduler

    def _rebuild_student_optimizer(self) -> None:
        self.optimizer, self.scheduler = self._build_optimizer_and_scheduler(self.epochs, self.lr)

    def _load_pretrained_encoder(self, path: str):
        if not os.path.exists(path):
            if self.rank == 0:
                print(f"  [WARN] Program pretrain checkpoint not found: {path}")
            return
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt.get("encoder")
        if state is None and ckpt.get("model_state"):
            state = {
                k[len("encoder."):]: v
                for k, v in ckpt["model_state"].items()
                if k.startswith("encoder.")
            }
        if not state:
            if self.rank == 0:
                print(f"  [WARN] No encoder state in pretrain checkpoint: {path}")
            return
        current = self.raw_model.encoder.state_dict()
        matched = {k: v for k, v in state.items() if k in current and tuple(v.shape) == tuple(current[k].shape)}
        self.raw_model.encoder.load_state_dict(matched, strict=False)
        if self.rank == 0:
            print(f"  Loaded {len(matched)}/{len(current)} encoder tensors from {path}")

    def _move(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in batch.items():
            out[k] = v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
        return out

    def _fit_weights(self):
        fam = torch.zeros(len(PROGRAM_FAMILIES), dtype=torch.float64, device=self.device)
        mov = torch.zeros(len(MOVING_HANDS), dtype=torch.float64, device=self.device)
        hand = torch.zeros(len(HAND_CONTEXTS), dtype=torch.float64, device=self.device)
        motion = torch.zeros(len(MOTION_STYLES), dtype=torch.float64, device=self.device)
        obj = torch.zeros(len(OBJECT_CONTEXTS), dtype=torch.float64, device=self.device)
        stg = torch.zeros(len(STAGE_NAMES), dtype=torch.float64, device=self.device)
        act = torch.zeros(self.action_token_count, dtype=torch.float64, device=self.device)
        tag_pos = torch.zeros(len(PROGRAM_TAGS), dtype=torch.float64, device=self.device)
        tag_total = 0.0
        used_metadata_fast_path = False
        ds = getattr(self.train_loader, "dataset_ref", None)
        if ds is not None and hasattr(ds, "session_index_array") and hasattr(ds, "sessions") and hasattr(ds, "train_seen_stages"):
            try:
                sess_idx = np.asarray(ds.session_index_array(), dtype=np.int64)
                train_seen = list(getattr(ds, "train_seen_stages"))
                for si in sess_idx.tolist():
                    rec = ds.sessions[int(si)]
                    label = encode_program_label(rec.stage, rec.moving_hand, train_seen)
                    fam[int(label["program_family_label"])] += 1.0
                    mov[int(label["moving_hand_label"])] += 1.0
                    hand[int(label["hand_context_label"])] += 1.0
                    motion[int(label["motion_style_label"])] += 1.0
                    obj[int(label["object_context_label"])] += 1.0
                    stg[int(label["program_stage_label"])] += 1.0
                    tag_pos += torch.as_tensor(label["program_tag_multi"], dtype=torch.float64, device=self.device)
                tag_total = float(sess_idx.shape[0])
                if hasattr(ds, "primary_tag_mask"):
                    self.primary_tag_mask = torch.as_tensor(np.asarray(ds.primary_tag_mask, dtype=bool)).cpu()
                if hasattr(ds, "train_stage_mask"):
                    self.train_stage_mask = torch.as_tensor(np.asarray(ds.train_stage_mask, dtype=bool)).cpu()
                used_metadata_fast_path = tag_total > 0
            except Exception as exc:
                used_metadata_fast_path = False
                if self.rank == 0:
                    print(f"  [WARN] Program metadata class-weight path failed; falling back to DataLoader counts: {exc}")
        if not used_metadata_fast_path:
            for i, batch in enumerate(self.train_loader):
                b = self._move(batch)
                fam += torch.bincount(b["program_family_label"], minlength=len(PROGRAM_FAMILIES)).double()
                mov += torch.bincount(b["moving_hand_label"], minlength=len(MOVING_HANDS)).double()
                if "hand_context_label" in b:
                    hand += torch.bincount(b["hand_context_label"], minlength=len(HAND_CONTEXTS)).double()
                if "motion_style_label" in b:
                    motion += torch.bincount(b["motion_style_label"], minlength=len(MOTION_STYLES)).double()
                if "object_context_label" in b:
                    obj += torch.bincount(b["object_context_label"], minlength=len(OBJECT_CONTEXTS)).double()
                stg += torch.bincount(b["program_stage_label"], minlength=len(STAGE_NAMES)).double()
                if "program_action_token_label" in b:
                    act += torch.bincount(
                        b["program_action_token_label"].reshape(-1),
                        minlength=self.action_token_count,
                    ).double()
                tag_pos += b["program_tag_multi"].double().sum(dim=0)
                tag_total += float(b["program_tag_multi"].shape[0])
                self.primary_tag_mask = b["primary_tag_mask"].detach().cpu().bool()
                self.train_stage_mask = b["train_stage_mask"].detach().cpu().bool()
                if i >= 512:
                    break
        if self.world_size > 1:
            for t in (fam, mov, hand, motion, obj, stg, act, tag_pos):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
            total_t = torch.tensor(tag_total, dtype=torch.float64, device=self.device)
            dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
            tag_total = float(total_t.item())

        def inv_weight(c: torch.Tensor) -> torch.Tensor:
            w = 1.0 / torch.sqrt(c.clamp(min=1.0))
            w = w * (w.numel() / w.sum().clamp(min=1e-8))
            return w.clamp(0.2, 5.0).float().cpu()

        self.family_weights = inv_weight(fam)
        self.moving_weights = inv_weight(mov)
        self.hand_context_weights = inv_weight(hand)
        self.motion_style_weights = inv_weight(motion)
        self.object_context_weights = inv_weight(obj)
        self.stage_weights = inv_weight(stg)
        self.action_token_weights = inv_weight(act) if float(act.sum().item()) > 0.0 else torch.ones(self.action_token_count)
        neg = max(tag_total, 1.0) - tag_pos
        self.tag_pos_weight = (neg / tag_pos.clamp(min=1.0)).clamp(0.5, 12.0).float().cpu()
        if self.rank == 0:
            suffix = " (metadata fast path)" if used_metadata_fast_path else ""
            print(f"  Program class weights fitted{suffix}.")

    def _tag_loss(self, logits: torch.Tensor, target: torch.Tensor, tag_mask: torch.Tensor) -> torch.Tensor:
        pos_weight = self.tag_pos_weight.to(logits.device, logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
        prob = torch.sigmoid(logits)
        pt = target * prob + (1.0 - target) * (1.0 - prob)
        focal = (1.0 - pt).clamp(min=0.0).pow(self.focal_gamma)
        mask = tag_mask.to(logits.device, logits.dtype).view(1, -1)
        return (bce * focal * mask).sum() / (mask.sum().clamp(min=1.0) * logits.shape[0])

    def _all_gather_detached(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.detach().contiguous()
        if self.world_size <= 1 or not dist.is_available() or not dist.is_initialized():
            return tensor
        parts = [torch.zeros_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(parts, tensor)
        return torch.cat(parts, dim=0)

    def _all_gather_with_grad(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.contiguous()
        if self.world_size <= 1 or not dist.is_available() or not dist.is_initialized():
            return tensor
        parts = [torch.zeros_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(parts, tensor)
        parts[int(self.rank)] = tensor
        return torch.cat(parts, dim=0)

    def _metric_bank(self, key: str, dim: int, device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
        bank = self.metric_memory.get(key)
        if (
            bank is None
            or int(bank.get("dim", -1)) != int(dim)
            or bank["emb"].device != device
            or bank["emb"].dtype != dtype
        ):
            size = max(int(self.metric_memory_size), 0)
            bank = {
                "emb": torch.zeros(size, dim, device=device, dtype=dtype),
                "labels": torch.full((size,), -1, device=device, dtype=torch.long),
                "ptr": 0,
                "filled": 0,
                "dim": int(dim),
            }
            self.metric_memory[key] = bank
        return bank

    def _memory_reference(self, key: Optional[str], emb: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gathered_emb = self._all_gather_detached(F.normalize(emb, dim=-1))
        gathered_labels = self._all_gather_detached(labels.to(torch.long))
        refs = [gathered_emb]
        ref_labels = [gathered_labels]
        if key is not None and self.metric_memory_size > 0:
            bank = self._metric_bank(key, emb.shape[-1], emb.device, emb.dtype)
            filled = int(bank.get("filled", 0))
            if filled > 0:
                refs.append(bank["emb"][:filled].detach())
                ref_labels.append(bank["labels"][:filled].detach())
        return torch.cat(refs, dim=0), torch.cat(ref_labels, dim=0)

    def _update_metric_memory(self, key: str, emb: torch.Tensor, labels: torch.Tensor) -> None:
        if self.metric_memory_size <= 0:
            return
        z = self._all_gather_detached(F.normalize(emb, dim=-1))
        y = self._all_gather_detached(labels.to(torch.long))
        valid = y >= 0
        if not bool(valid.any()):
            return
        z = z[valid]
        y = y[valid]
        bank = self._metric_bank(key, z.shape[-1], z.device, z.dtype)
        size = int(bank["emb"].shape[0])
        if size <= 0:
            return
        if z.shape[0] > size:
            z = z[-size:]
            y = y[-size:]
        n = int(z.shape[0])
        ptr = int(bank["ptr"])
        idx = (torch.arange(n, device=z.device) + ptr) % size
        bank["emb"][idx] = z
        bank["labels"][idx] = y
        bank["ptr"] = int((ptr + n) % size)
        bank["filled"] = int(min(size, int(bank.get("filled", 0)) + n))

    def _update_all_metric_memory(self, out: Mapping[str, Any], batch: Mapping[str, Any]) -> None:
        embeddings = out.get("embeddings", {})
        if not isinstance(embeddings, Mapping):
            return
        if "stage" in embeddings:
            self._update_metric_memory("stage", embeddings["stage"], batch["program_stage_label"])
        if "program" in embeddings:
            self._update_metric_memory("program", embeddings["program"], batch["program_stage_label"])
        hist_feat = self._stage_hist_feature(out, self._predicted_action_hist(out))
        if hist_feat is not None:
            self._update_metric_memory("stage_hist", hist_feat, batch["program_stage_label"])
        teacher = out.get("teacher")
        if isinstance(teacher, Mapping):
            teacher_hist_feat = self._stage_hist_feature(teacher, self._predicted_action_hist(teacher))
            if teacher_hist_feat is not None:
                self._update_metric_memory("teacher_stage_hist", teacher_hist_feat, batch["program_stage_label"])
        if "family" in embeddings:
            self._update_metric_memory("family", embeddings["family"], batch["program_family_label"])
        if "primitive" in embeddings:
            self._update_metric_memory("primitive", embeddings["primitive"], batch["program_family_label"])
        if "hand_context" in embeddings and "hand_context_label" in batch:
            self._update_metric_memory("hand_context", embeddings["hand_context"], batch["hand_context_label"])

    def _prototype_loss(
        self,
        emb: torch.Tensor,
        labels: torch.Tensor,
        num_classes: int,
        memory_key: Optional[str] = None,
    ) -> torch.Tensor:
        zero = emb.sum() * 0.0
        if emb.shape[0] < 1:
            return zero
        z = F.normalize(emb, dim=-1)
        ref_z, ref_labels = self._memory_reference(memory_key, emb, labels)
        valid_ref = (ref_labels >= 0) & (ref_labels < int(num_classes))
        ref_z = ref_z[valid_ref]
        ref_labels = ref_labels[valid_ref]
        if ref_z.shape[0] < 4:
            return zero
        classes = torch.unique(ref_labels)
        protos = []
        present = []
        for cls in classes:
            sel = ref_labels == cls
            if int(sel.sum().item()) >= 2:
                protos.append(F.normalize(ref_z[sel].mean(dim=0), dim=0))
                present.append(cls)
        if len(protos) < 2:
            return zero
        proto = torch.stack(protos, dim=0)
        present_t = torch.stack(present)
        remap = torch.full((int(num_classes),), -1, dtype=torch.long, device=emb.device)
        remap[present_t] = torch.arange(present_t.numel(), device=emb.device)
        valid = (labels >= 0) & (labels < int(num_classes)) & (remap[labels] >= 0)
        if not bool(valid.any()):
            return zero
        logits = z[valid] @ proto.t() / max(self.prototype_temperature, 1e-4)
        return F.cross_entropy(logits, remap[labels[valid]])

    def _semantic_stage_loss(self, out: Mapping[str, Any], labels: torch.Tensor) -> torch.Tensor:
        proto = out.get("stage_semantic_prototypes")
        if proto is None:
            return out["embeddings"]["stage"].sum() * 0.0
        logits = F.normalize(out["embeddings"]["stage"], dim=-1) @ F.normalize(proto, dim=-1).t()
        logits = logits / max(self.prototype_temperature, 1e-4)
        return F.cross_entropy(logits, labels)

    def _adapter_stage_loss(self, out: Mapping[str, Any], labels: torch.Tensor) -> torch.Tensor:
        """Train the embedding/logit space toward the v3 support adapter.

        The support side is the detached metric memory from previous batches;
        the query side is the current batch, so gradients shape the current
        embedding/head without leaking query labels into the fitted prototypes.
        """
        zero = out["stage_logits"].sum() * 0.0
        if self.metric_memory_size <= 0 or "stage" not in out.get("embeddings", {}):
            return zero
        bank = self.metric_memory.get("stage")
        if bank is None or int(bank.get("filled", 0)) < 8:
            return zero
        filled = int(bank.get("filled", 0))
        ref_z = bank["emb"][:filled].detach()
        ref_y = bank["labels"][:filled].detach().to(torch.long)
        valid_ref = (ref_y >= 0) & (ref_y < len(STAGE_NAMES))
        if int(valid_ref.sum().item()) < 8:
            return zero
        ref_z = F.normalize(ref_z[valid_ref], dim=-1)
        ref_y = ref_y[valid_ref]
        classes = torch.unique(ref_y)
        protos = []
        present = []
        for cls in classes:
            sel = ref_y == cls
            if int(sel.sum().item()) >= 1:
                protos.append(F.normalize(ref_z[sel].mean(dim=0), dim=0))
                present.append(cls)
        if len(protos) < 2:
            return zero
        present_t = torch.stack(present).to(torch.long)
        remap = torch.full((len(STAGE_NAMES),), -1, dtype=torch.long, device=labels.device)
        remap[present_t] = torch.arange(present_t.numel(), device=labels.device)
        valid_q = (labels >= 0) & (labels < len(STAGE_NAMES)) & (remap[labels] >= 0)
        if not bool(valid_q.any()):
            return zero
        z = F.normalize(out["embeddings"]["stage"], dim=-1)
        proto = torch.stack(protos, dim=0)
        proto_logits = z[valid_q] @ proto.t() / max(self.adapter_temperature, 1e-4)
        raw_logits = out["stage_logits"][valid_q][:, present_t]
        parts = [
            float(self.adapter_prototype_weight) * proto_logits,
            float(self.adapter_raw_weight) * raw_logits,
        ]
        semantic_proto = out.get("stage_semantic_prototypes")
        if semantic_proto is not None:
            sem = F.normalize(semantic_proto, dim=-1)[present_t]
            sem_logits = z[valid_q] @ sem.t() / max(self.adapter_temperature, 1e-4)
            parts.append(float(self.adapter_semantic_weight) * sem_logits)
        logits = torch.stack(parts, dim=0).sum(dim=0)
        return F.cross_entropy(logits, remap[labels[valid_q]])

    def _program_supervised_loss(self, out: Mapping[str, Any], batch: Mapping[str, Any], stage_scale: float) -> torch.Tensor:
        family = batch["program_family_label"]
        tags = batch["program_tag_multi"].to(out["tag_logits"].dtype)
        hand_context = batch.get("hand_context_label")
        motion_style = batch.get("motion_style_label")
        object_context = batch.get("object_context_label")
        moving = batch["moving_hand_label"]
        stage = batch["program_stage_label"]
        seen = batch["program_stage_seen"].bool()
        tag_mask = batch["primary_tag_mask"].bool()
        loss = (
            self.family_loss_weight * F.cross_entropy(out["family_logits"], family, weight=self.family_weights.to(self.device))
            + self.tag_loss_weight * self._tag_loss(out["tag_logits"], tags, tag_mask)
            + self.moving_loss_weight * F.cross_entropy(out["moving_hand_logits"], moving, weight=self.moving_weights.to(self.device))
        )
        if hand_context is not None and "hand_context_logits" in out:
            loss = loss + self.hand_context_loss_weight * F.cross_entropy(
                out["hand_context_logits"], hand_context, weight=self.hand_context_weights.to(self.device)
            )
        if motion_style is not None and "motion_style_logits" in out:
            loss = loss + self.motion_style_loss_weight * F.cross_entropy(
                out["motion_style_logits"], motion_style, weight=self.motion_style_weights.to(self.device)
            )
        if object_context is not None and "object_context_logits" in out:
            loss = loss + self.object_context_loss_weight * F.cross_entropy(
                out["object_context_logits"], object_context, weight=self.object_context_weights.to(self.device)
            )
        if bool(seen.any()) and "stage_logits" in out:
            loss = loss + stage_scale * self.stage_loss_weight * F.cross_entropy(
                out["stage_logits"][seen],
                stage[seen],
                weight=self.stage_weights.to(self.device),
            )
        return loss

    def _teacher_metric_loss(self, teacher: Mapping[str, Any], batch: Mapping[str, Any]) -> torch.Tensor:
        """Train the pose teacher's embedding/prototype geometry.

        The teacher logits already get supervised CE/BCE.  Its embedding heads
        and semantic prototype projection are used for diagnostics and
        distillation, so they must also receive a real supervised signal.  This
        prevents DDP unused-parameter failures and makes the teacher upper-bound
        meaningful instead of leaving that branch randomly initialized.
        """
        zero = teacher["stage_logits"].sum() * 0.0
        embeddings = teacher.get("embeddings")
        proto = teacher.get("stage_semantic_prototypes")
        if not isinstance(embeddings, Mapping) or proto is None:
            return zero
        stage = batch["program_stage_label"].to(torch.long)
        proto = F.normalize(proto, dim=-1)
        target_proto = proto[stage]
        losses = []
        for key in ("program", "family", "primitive", "hand_context", "stage"):
            emb = embeddings.get(key)
            if emb is None:
                continue
            losses.append(1.0 - F.cosine_similarity(F.normalize(emb, dim=-1), target_proto, dim=-1).mean())
        stage_emb = embeddings.get("stage")
        if stage_emb is not None:
            logits = F.normalize(stage_emb, dim=-1) @ proto.t()
            logits = logits / max(self.prototype_temperature, 1e-4)
            losses.append(F.cross_entropy(logits, stage))
        action_emb = teacher.get("action_token_embeddings")
        if action_emb is not None:
            action_session = F.normalize(action_emb.reshape(action_emb.shape[0], -1, action_emb.shape[-1]).mean(dim=1), dim=-1)
            losses.append(1.0 - F.cosine_similarity(action_session, target_proto, dim=-1).mean())
        return torch.stack(losses).mean() if losses else zero

    def _kl_logits(self, student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
        t = max(float(temperature), 1e-4)
        return F.kl_div(
            F.log_softmax(student / t, dim=-1),
            F.softmax(teacher.detach() / t, dim=-1),
            reduction="batchmean",
        ) * (t * t)

    def _soft_token_ce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.to(device=logits.device, dtype=logits.dtype)
        target = target / target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_prob = F.log_softmax(logits, dim=-1)
        weights = self.action_token_weights.to(device=logits.device, dtype=logits.dtype)
        return -(target * log_prob * weights.view(1, -1)).sum(dim=-1).mean()

    @staticmethod
    def _hist_kl(pred_hist: torch.Tensor, target_hist: torch.Tensor) -> torch.Tensor:
        target = target_hist / target_hist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        pred = pred_hist / pred_hist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return F.kl_div((pred + 1e-8).log(), target.detach(), reduction="batchmean")

    def _predicted_action_hist(self, out: Mapping[str, Any]) -> Optional[torch.Tensor]:
        if "action_hist_logits" in out:
            return torch.softmax(out["action_hist_logits"], dim=-1)
        if "action_hist" in out and torch.is_tensor(out["action_hist"]):
            hist = out["action_hist"]
            return hist / hist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        if "action_token_logits" in out:
            logits = out["action_token_logits"]
            probs = torch.softmax(logits, dim=-1)
            return probs.reshape(probs.shape[0], -1, probs.shape[-1]).mean(dim=1)
        return None

    def _target_action_hist(self, batch: Mapping[str, Any], dtype: torch.dtype, device: torch.device) -> Optional[torch.Tensor]:
        soft_ref = batch.get("program_action_token_soft")
        if torch.is_tensor(soft_ref):
            soft_ref = soft_ref.to(device=device, dtype=dtype)
            return soft_ref.reshape(soft_ref.shape[0], -1, soft_ref.shape[-1]).mean(dim=1)
        hard_ref = batch.get("program_action_token_label")
        if torch.is_tensor(hard_ref):
            hard_ref = hard_ref.to(device=device, dtype=torch.long)
            one_hot = F.one_hot(hard_ref.reshape(hard_ref.shape[0], -1), num_classes=self.action_token_count).to(dtype)
            return one_hot.mean(dim=1)
        return None

    def _stage_hist_feature(self, out: Mapping[str, Any], hist: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        stage_emb = out.get("embeddings", {}).get("stage")
        if stage_emb is None or hist is None:
            return None
        return F.normalize(
            torch.cat([F.normalize(stage_emb, dim=-1), F.normalize(hist, dim=-1)], dim=-1),
            dim=-1,
        )

    @staticmethod
    def _support_condition_blocks(
        support: torch.Tensor,
        query: torch.Tensor,
        block_dims: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not block_dims or sum(int(x) for x in block_dims) != int(query.shape[-1]):
            mu = support.mean(dim=0, keepdim=True)
            sigma = support.std(dim=0, keepdim=True, unbiased=False).clamp_min(0.05)
            return F.normalize((support - mu) / sigma, dim=-1), F.normalize((query - mu) / sigma, dim=-1)
        s_parts = []
        q_parts = []
        start = 0
        for dim in [int(x) for x in block_dims]:
            s = support[:, start:start + dim]
            q = query[:, start:start + dim]
            mu = s.mean(dim=0, keepdim=True)
            sigma = s.std(dim=0, keepdim=True, unbiased=False).clamp_min(0.05)
            s_parts.append(F.normalize((s - mu) / sigma, dim=-1))
            q_parts.append(F.normalize((q - mu) / sigma, dim=-1))
            start += dim
        return F.normalize(torch.cat(s_parts, dim=-1), dim=-1), F.normalize(torch.cat(q_parts, dim=-1), dim=-1)

    def _balanced_support_from_bank(
        self,
        key: str,
        query_labels: torch.Tensor,
        dim: int,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.metric_memory_size <= 0:
            return None, None
        bank = self.metric_memory.get(key)
        if bank is None or int(bank.get("filled", 0)) < max(self.episodic_min_support, 4):
            return None, None
        filled = int(bank.get("filled", 0))
        support_z = bank["emb"][:filled].detach()
        support_y = bank["labels"][:filled].detach().to(torch.long)
        valid = (support_y >= 0) & (support_y < len(STAGE_NAMES))
        support_z = support_z[valid]
        support_y = support_y[valid]
        if support_z.numel() == 0:
            return None, None
        wanted = torch.unique(query_labels.detach().to(torch.long))
        wanted = wanted[(wanted >= 0) & (wanted < len(STAGE_NAMES))]
        if wanted.numel() < 2:
            wanted = torch.unique(support_y)
        pieces = []
        labels = []
        per_class = max(int(self.episodic_support_per_class), 1)
        for cls in wanted.tolist():
            idx = torch.nonzero(support_y == int(cls), as_tuple=False).flatten()
            if int(idx.numel()) < 1:
                continue
            if int(idx.numel()) > per_class:
                idx = idx[torch.randperm(int(idx.numel()), device=idx.device)[:per_class]]
            pieces.append(support_z[idx])
            labels.append(support_y[idx])
        if len(pieces) < 2:
            return None, None
        z = torch.cat(pieces, dim=0).to(dtype=dtype)
        y = torch.cat(labels, dim=0).to(torch.long)
        if int(z.shape[-1]) != int(dim):
            return None, None
        return z, y

    def _support_conditioned_episode_loss(self, out: Mapping[str, Any], labels: torch.Tensor) -> torch.Tensor:
        zero = out["stage_logits"].sum() * 0.0
        pred_hist = self._predicted_action_hist(out)
        query_feat = self._stage_hist_feature(out, pred_hist)
        if query_feat is None:
            return zero
        query_feat = self._all_gather_with_grad(query_feat)
        query_labels = self._all_gather_detached(labels.to(torch.long))
        valid_q = (query_labels >= 0) & (query_labels < len(STAGE_NAMES))
        query_feat = query_feat[valid_q]
        query_labels = query_labels[valid_q]
        if query_feat.shape[0] < 2:
            return zero
        support_feat, support_labels = self._balanced_support_from_bank(
            "stage_hist",
            query_labels,
            dim=int(query_feat.shape[-1]),
            dtype=query_feat.dtype,
        )
        if support_feat is None or support_labels is None or support_feat.shape[0] < max(self.episodic_min_support, 4):
            return zero
        classes = torch.unique(support_labels)
        if int(classes.numel()) < 2:
            return zero
        remap = torch.full((len(STAGE_NAMES),), -1, dtype=torch.long, device=query_feat.device)
        remap[classes] = torch.arange(classes.numel(), device=query_feat.device)
        valid_q = remap[query_labels] >= 0
        if not bool(valid_q.any()):
            return zero
        query_feat = query_feat[valid_q]
        query_labels = query_labels[valid_q]
        support_z, query_z = self._support_condition_blocks(
            support_feat.to(device=query_feat.device),
            query_feat,
            [int(out["embeddings"]["stage"].shape[-1]), int(self.action_token_count)],
        )
        protos = []
        for cls in classes.tolist():
            protos.append(F.normalize(support_z[support_labels.to(query_feat.device) == int(cls)].mean(dim=0), dim=0))
        proto = torch.stack(protos, dim=0)
        proto_logits = query_z @ proto.t() / max(self.episodic_temperature, 1e-4)
        target = remap[query_labels]
        proto_loss = F.cross_entropy(proto_logits, target)

        xs = torch.cat([support_z, torch.ones(support_z.shape[0], 1, device=support_z.device, dtype=support_z.dtype)], dim=1)
        xq = torch.cat([query_z, torch.ones(query_z.shape[0], 1, device=query_z.device, dtype=query_z.dtype)], dim=1)
        y = F.one_hot(remap[support_labels.to(query_feat.device)], num_classes=int(classes.numel())).to(dtype=torch.float32)
        # CUDA linalg solve/pinv does not support bfloat16. This ridge block is
        # tiny relative to the model forward, so force it to fp32 outside AMP.
        amp_off = (
            torch.amp.autocast(xs.device.type, enabled=False)
            if xs.device.type in {"cuda", "cpu"}
            else nullcontext()
        )
        with amp_off:
            xs32 = xs.float()
            xq32 = xq.float()
            y32 = y.float()
            a = xs32.t() @ xs32
            eye = torch.eye(a.shape[0], device=a.device, dtype=torch.float32) * float(self.episodic_ridge_alpha)
            eye[-1, -1] = 0.0
            b = xs32.t() @ y32
            system = (a + eye).float()
            try:
                w = torch.linalg.solve(system, b)
            except (RuntimeError, NotImplementedError):
                w = torch.linalg.pinv(system) @ b
            ridge_logits = xq32 @ w
        ridge_logits = ridge_logits.to(dtype=query_feat.dtype)
        ridge_loss = F.cross_entropy(ridge_logits, target)
        return self.episodic_prototype_weight * proto_loss + self.episodic_ridge_weight * ridge_loss

    def _teacher_distill_loss(self, out: Mapping[str, Any]) -> torch.Tensor:
        teacher = out.get("teacher")
        if not isinstance(teacher, Mapping):
            return out["stage_logits"].sum() * 0.0
        losses = [
            self._kl_logits(out["family_logits"], teacher["family_logits"], self.distill_temperature),
            self._kl_logits(out["hand_context_logits"], teacher["hand_context_logits"], self.distill_temperature),
            self._kl_logits(out["motion_style_logits"], teacher["motion_style_logits"], self.distill_temperature),
            self._kl_logits(out["object_context_logits"], teacher["object_context_logits"], self.distill_temperature),
            self._kl_logits(out["moving_hand_logits"], teacher["moving_hand_logits"], self.distill_temperature),
            self._kl_logits(out["stage_logits"], teacher["stage_logits"], self.distill_temperature),
            F.binary_cross_entropy_with_logits(out["tag_logits"], torch.sigmoid(teacher["tag_logits"].detach())),
        ]
        return torch.stack(losses).mean()

    def _teacher_embedding_loss(self, out: Mapping[str, Any]) -> torch.Tensor:
        teacher = out.get("teacher")
        if not isinstance(teacher, Mapping):
            return out["stage_logits"].sum() * 0.0
        losses = []
        for key in ("stage", "program", "family", "primitive", "hand_context"):
            s = out.get("embeddings", {}).get(key)
            t = teacher.get("embeddings", {}).get(key)
            if s is None or t is None:
                continue
            losses.append(1.0 - F.cosine_similarity(s, t.detach(), dim=-1).mean())
        return torch.stack(losses).mean() if losses else out["stage_logits"].sum() * 0.0

    def _teacher_contrastive_loss(self, out: Mapping[str, Any]) -> torch.Tensor:
        teacher = out.get("teacher")
        if not isinstance(teacher, Mapping):
            return out["stage_logits"].sum() * 0.0
        s = out.get("embeddings", {}).get("stage")
        t = teacher.get("embeddings", {}).get("stage")
        if s is None or t is None or s.shape[0] < 2:
            return out["stage_logits"].sum() * 0.0
        logits = F.normalize(s, dim=-1) @ F.normalize(t.detach(), dim=-1).t()
        logits = logits / max(self.prototype_temperature, 1e-4)
        target = torch.arange(s.shape[0], device=s.device)
        return F.cross_entropy(logits, target)

    def _teacher_relational_loss(self, out: Mapping[str, Any]) -> torch.Tensor:
        teacher = out.get("teacher")
        if not isinstance(teacher, Mapping):
            return out["stage_logits"].sum() * 0.0
        losses = []

        def add_pairwise(student_feat: Optional[torch.Tensor], teacher_feat: Optional[torch.Tensor]) -> None:
            if student_feat is None or teacher_feat is None:
                return
            s = self._all_gather_with_grad(F.normalize(student_feat, dim=-1))
            t = self._all_gather_detached(F.normalize(teacher_feat.detach(), dim=-1))
            if s.shape[0] < 3 or s.shape != t.shape:
                return
            sim_s = s @ s.t()
            sim_t = t @ t.t()
            mask = ~torch.eye(sim_s.shape[0], dtype=torch.bool, device=sim_s.device)
            losses.append(F.mse_loss(sim_s[mask], sim_t[mask]))
            logits_s = sim_s / max(self.relational_temperature, 1e-4)
            logits_t = sim_t / max(self.relational_temperature, 1e-4)
            logits_s = logits_s.masked_fill(~mask, -1e4)
            logits_t = logits_t.masked_fill(~mask, -1e4)
            losses.append(
                F.kl_div(
                    F.log_softmax(logits_s, dim=-1),
                    F.softmax(logits_t.detach(), dim=-1),
                    reduction="batchmean",
                )
            )

        add_pairwise(out.get("embeddings", {}).get("stage"), teacher.get("embeddings", {}).get("stage"))
        add_pairwise(
            self._stage_hist_feature(out, self._predicted_action_hist(out)),
            self._stage_hist_feature(teacher, self._predicted_action_hist(teacher)),
        )
        if not losses:
            return out["stage_logits"].sum() * 0.0
        return torch.stack(losses).mean()

    def _stage_scale(self, epoch: int) -> float:
        if epoch < self.stage_start_epoch:
            return 0.0
        return min((epoch - self.stage_start_epoch + 1) / float(self.stage_ramp_epochs), 1.0)

    def _compute_loss(self, out: Mapping[str, Any], batch: Mapping[str, Any], epoch: int = 1) -> Tuple[torch.Tensor, Dict[str, float]]:
        family = batch["program_family_label"]
        tags = batch["program_tag_multi"].to(out["tag_logits"].dtype)
        hand_context = batch.get("hand_context_label")
        motion_style = batch.get("motion_style_label")
        object_context = batch.get("object_context_label")
        moving = batch["moving_hand_label"]
        stage = batch["program_stage_label"]
        seen = batch["program_stage_seen"].bool()
        tag_mask = batch["primary_tag_mask"].bool()
        stage_scale = self._stage_scale(epoch)
        fam_loss = F.cross_entropy(out["family_logits"], family, weight=self.family_weights.to(self.device))
        tag_loss = self._tag_loss(out["tag_logits"], tags, tag_mask)
        mov_loss = F.cross_entropy(out["moving_hand_logits"], moving, weight=self.moving_weights.to(self.device))
        hand_loss = (
            F.cross_entropy(out["hand_context_logits"], hand_context, weight=self.hand_context_weights.to(self.device))
            if hand_context is not None and "hand_context_logits" in out
            else out["stage_logits"].new_zeros(())
        )
        motion_style_loss = (
            F.cross_entropy(out["motion_style_logits"], motion_style, weight=self.motion_style_weights.to(self.device))
            if motion_style is not None and "motion_style_logits" in out
            else out["stage_logits"].new_zeros(())
        )
        object_loss = (
            F.cross_entropy(out["object_context_logits"], object_context, weight=self.object_context_weights.to(self.device))
            if object_context is not None and "object_context_logits" in out
            else out["stage_logits"].new_zeros(())
        )
        if bool(seen.any()):
            stage_loss = F.cross_entropy(
                out["stage_logits"][seen],
                stage[seen],
                weight=self.stage_weights.to(self.device),
            )
        else:
            stage_loss = out["stage_logits"].new_zeros(())
        stage_proto_loss = self._prototype_loss(out["embeddings"]["stage"], stage, len(STAGE_NAMES), memory_key="stage")
        family_proto_loss = self._prototype_loss(out["embeddings"]["family"], family, len(PROGRAM_FAMILIES), memory_key="family")
        primitive_proto_loss = (
            self._prototype_loss(out["embeddings"]["primitive"], family, len(PROGRAM_FAMILIES), memory_key="primitive")
            if "primitive" in out.get("embeddings", {})
            else family_proto_loss * 0.0
        )
        program_proto_loss = self._prototype_loss(out["embeddings"]["program"], stage, len(STAGE_NAMES), memory_key="program")
        hand_proto_loss = (
            self._prototype_loss(out["embeddings"]["hand_context"], hand_context, len(HAND_CONTEXTS), memory_key="hand_context")
            if hand_context is not None and "hand_context" in out.get("embeddings", {})
            else stage_proto_loss * 0.0
        )
        proto_loss = (
            family_proto_loss + 0.35 * primitive_proto_loss + 0.25 * hand_proto_loss
            + stage_scale * 0.5 * (stage_proto_loss + program_proto_loss)
        )
        semantic_loss = self._semantic_stage_loss(out, stage)
        adapter_loss = self._adapter_stage_loss(out, stage)
        teacher_metric_loss = out["stage_logits"].sum() * 0.0
        teacher_loss = out["stage_logits"].sum() * 0.0
        teacher_trainable = isinstance(out.get("teacher"), Mapping) and not bool(getattr(self.raw_model, "pose_teacher_frozen", False))
        if teacher_trainable:
            teacher_loss = self._program_supervised_loss(out["teacher"], batch, stage_scale)
            teacher_metric_loss = self._teacher_metric_loss(out["teacher"], batch)
        distill_scale = 0.0 if epoch <= self.teacher_warmup_epochs else 1.0
        distill_logit_loss = self._teacher_distill_loss(out)
        distill_embedding_loss = self._teacher_embedding_loss(out)
        distill_contrastive_loss = self._teacher_contrastive_loss(out)
        relational_distill_loss = self._teacher_relational_loss(out)
        episodic_loss = (
            self._support_conditioned_episode_loss(out, stage)
            if epoch >= self.episodic_start_epoch
            else out["stage_logits"].sum() * 0.0
        )
        action_token_loss = out["stage_logits"].sum() * 0.0
        teacher_action_token_loss = out["stage_logits"].sum() * 0.0
        teacher_action_hist_loss = out["stage_logits"].sum() * 0.0
        action_token_distill_loss = out["stage_logits"].sum() * 0.0
        action_hist_loss = out["stage_logits"].sum() * 0.0
        action_hist_distill_loss = out["stage_logits"].sum() * 0.0
        action_hist_contrastive_loss = out["stage_logits"].sum() * 0.0
        action_embedding_distill_loss = out["stage_logits"].sum() * 0.0
        action_embedding_self_loss = out["stage_logits"].sum() * 0.0
        pred_hist = self._predicted_action_hist(out)
        ref_hist = self._target_action_hist(batch, out["stage_logits"].dtype, out["stage_logits"].device)
        if pred_hist is not None and ref_hist is not None:
            action_hist_loss = self._hist_kl(pred_hist, ref_hist) + F.mse_loss(pred_hist, ref_hist)
            hist_feat = self._stage_hist_feature(out, pred_hist)
            if hist_feat is not None:
                action_hist_contrastive_loss = self._prototype_loss(
                    hist_feat,
                    stage,
                    len(STAGE_NAMES),
                    memory_key="stage_hist",
                )
        if "program_action_token_label" in batch and "action_token_logits" in out:
            action_ref = batch["program_action_token_label"].to(torch.long)
            action_logits = out["action_token_logits"]
            flat_logits = action_logits.reshape(-1, action_logits.shape[-1])
            flat_ref = action_ref.reshape(-1)
            hard_loss = F.cross_entropy(flat_logits, flat_ref, weight=self.action_token_weights.to(self.device))
            soft_ref = batch.get("program_action_token_soft")
            if torch.is_tensor(soft_ref):
                soft_ref = soft_ref.to(device=action_logits.device, dtype=action_logits.dtype)
                soft_loss = self._soft_token_ce(flat_logits, soft_ref.reshape(-1, soft_ref.shape[-1]))
            else:
                soft_loss = hard_loss
            action_token_loss = (
                self.action_token_hard_weight * hard_loss
                + self.action_token_soft_weight * soft_loss
            )
            teacher = out.get("teacher")
            if isinstance(teacher, Mapping):
                teacher_hist = self._predicted_action_hist(teacher)
                if pred_hist is not None and teacher_hist is not None:
                    action_hist_distill_loss = self._hist_kl(pred_hist, teacher_hist.detach()) + F.mse_loss(pred_hist, teacher_hist.detach())
                    if ref_hist is not None and teacher_trainable:
                        teacher_action_hist_loss = self._hist_kl(teacher_hist, ref_hist) + F.mse_loss(teacher_hist, ref_hist)
            if isinstance(teacher, Mapping) and "action_token_logits" in teacher:
                teacher_logits = teacher["action_token_logits"]
                flat_teacher = teacher_logits.reshape(-1, teacher_logits.shape[-1])
                if teacher_trainable:
                    teacher_hard = F.cross_entropy(flat_teacher, flat_ref, weight=self.action_token_weights.to(self.device))
                    if torch.is_tensor(soft_ref):
                        teacher_soft = self._soft_token_ce(flat_teacher, soft_ref.reshape(-1, soft_ref.shape[-1]))
                    else:
                        teacher_soft = teacher_hard
                    teacher_action_token_loss = (
                        self.action_token_hard_weight * teacher_hard
                        + self.action_token_soft_weight * teacher_soft
                    )
                action_token_distill_loss = self._kl_logits(
                    flat_logits,
                    flat_teacher.detach(),
                    self.distill_temperature,
                )
                s_emb = out.get("action_token_embeddings")
                t_emb = teacher.get("action_token_embeddings")
                if s_emb is not None and t_emb is not None:
                    action_embedding_distill_loss = 1.0 - F.cosine_similarity(
                        F.normalize(s_emb.reshape(-1, s_emb.shape[-1]), dim=-1),
                        F.normalize(t_emb.detach().reshape(-1, t_emb.shape[-1]), dim=-1),
                        dim=-1,
                    ).mean()
            s_emb = out.get("action_token_embeddings")
            stage_emb = out.get("embeddings", {}).get("stage")
            if s_emb is not None and stage_emb is not None:
                action_session = F.normalize(s_emb.reshape(s_emb.shape[0], -1, s_emb.shape[-1]).mean(dim=1), dim=-1)
                action_embedding_self_loss = 1.0 - F.cosine_similarity(
                    action_session,
                    F.normalize(stage_emb.detach(), dim=-1),
                    dim=-1,
                ).mean()
        clip_consistency = out["stage_logits"].sum() * 0.0
        diagnostic_loss = out["stage_logits"].sum() * 0.0
        clip_logits = out.get("clip_logits")
        if isinstance(clip_logits, Mapping):
            k = int(clip_logits["family_logits"].shape[1])
            flat_family = family[:, None].expand(-1, k).reshape(-1)
            flat_hand = hand_context[:, None].expand(-1, k).reshape(-1) if hand_context is not None else None
            flat_motion_style = motion_style[:, None].expand(-1, k).reshape(-1) if motion_style is not None else None
            flat_object = object_context[:, None].expand(-1, k).reshape(-1) if object_context is not None else None
            flat_moving = moving[:, None].expand(-1, k).reshape(-1)
            flat_stage = stage[:, None].expand(-1, k).reshape(-1)
            flat_seen = seen[:, None].expand(-1, k).reshape(-1)
            flat_tags = tags[:, None, :].expand(-1, k, -1).reshape(-1, tags.shape[-1])
            flat_mask = tag_mask
            clip_family = F.cross_entropy(
                clip_logits["family_logits"].reshape(-1, clip_logits["family_logits"].shape[-1]),
                flat_family,
                weight=self.family_weights.to(self.device),
            )
            clip_tag = self._tag_loss(
                clip_logits["tag_logits"].reshape(-1, clip_logits["tag_logits"].shape[-1]),
                flat_tags,
                flat_mask,
            )
            clip_moving = F.cross_entropy(
                clip_logits["moving_hand_logits"].reshape(-1, clip_logits["moving_hand_logits"].shape[-1]),
                flat_moving,
                weight=self.moving_weights.to(self.device),
            )
            clip_hand = (
                F.cross_entropy(
                    clip_logits["hand_context_logits"].reshape(-1, clip_logits["hand_context_logits"].shape[-1]),
                    flat_hand,
                    weight=self.hand_context_weights.to(self.device),
                )
                if flat_hand is not None and "hand_context_logits" in clip_logits
                else clip_family * 0.0
            )
            clip_motion_style = (
                F.cross_entropy(
                    clip_logits["motion_style_logits"].reshape(-1, clip_logits["motion_style_logits"].shape[-1]),
                    flat_motion_style,
                    weight=self.motion_style_weights.to(self.device),
                )
                if flat_motion_style is not None and "motion_style_logits" in clip_logits
                else clip_family * 0.0
            )
            clip_object = (
                F.cross_entropy(
                    clip_logits["object_context_logits"].reshape(-1, clip_logits["object_context_logits"].shape[-1]),
                    flat_object,
                    weight=self.object_context_weights.to(self.device),
                )
                if flat_object is not None and "object_context_logits" in clip_logits
                else clip_family * 0.0
            )
            if bool(flat_seen.any()):
                clip_stage = F.cross_entropy(
                    clip_logits["stage_logits"].reshape(-1, clip_logits["stage_logits"].shape[-1])[flat_seen],
                    flat_stage[flat_seen],
                    weight=self.stage_weights.to(self.device),
                )
            else:
                clip_stage = clip_family * 0.0
            clip_consistency = (
                clip_family + clip_tag + 0.25 * clip_moving
                + 0.15 * (clip_hand + clip_motion_style + clip_object)
                + stage_scale * 0.5 * clip_stage
            )
        diag_logits = out.get("clip_diagnostic_logits") if isinstance(out.get("clip_diagnostic_logits"), Mapping) else out.get("diagnostic_logits")
        if isinstance(diag_logits, Mapping):
            losses = []
            for factor, batch_key in _DIAG_BATCH_KEYS.items():
                if factor not in diag_logits or batch_key not in batch:
                    continue
                logits = diag_logits[factor]
                target = batch[batch_key]
                if logits.dim() == 3:
                    losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1)))
                else:
                    losses.append(F.cross_entropy(logits, target.reshape(-1)))
            if losses:
                diagnostic_loss = torch.stack(losses).mean()
        loss = (
            self.family_loss_weight * fam_loss
            + self.tag_loss_weight * tag_loss
            + self.hand_context_loss_weight * hand_loss
            + self.motion_style_loss_weight * motion_style_loss
            + self.object_context_loss_weight * object_loss
            + self.moving_loss_weight * mov_loss
            + stage_scale * self.stage_loss_weight * stage_loss
            + self.prototype_loss_weight * proto_loss
            + self.semantic_proto_loss_weight * semantic_loss
            + stage_scale * self.adapter_loss_weight * adapter_loss
            + self.teacher_loss_weight * teacher_loss
            + self.teacher_loss_weight * (teacher_action_token_loss + teacher_action_hist_loss)
            + self.teacher_metric_loss_weight * teacher_metric_loss
            + distill_scale * self.distill_logit_weight * distill_logit_loss
            + distill_scale * self.distill_embedding_weight * distill_embedding_loss
            + distill_scale * self.distill_contrastive_weight * distill_contrastive_loss
            + distill_scale * self.relational_distill_weight * relational_distill_loss
            + stage_scale * self.episodic_loss_weight * episodic_loss
            + self.action_token_loss_weight * action_token_loss
            + self.action_hist_loss_weight * action_hist_loss
            + self.action_hist_contrastive_weight * action_hist_contrastive_loss
            + self.action_embedding_self_weight * action_embedding_self_loss
            + distill_scale * self.action_token_distill_weight * action_token_distill_loss
            + distill_scale * self.action_hist_distill_weight * action_hist_distill_loss
            + distill_scale * self.action_embedding_distill_weight * action_embedding_distill_loss
            + self.clip_consistency_loss_weight * clip_consistency
            + self.diagnostic_loss_weight * diagnostic_loss
            + self._frozen_teacher_param_zero(out["stage_logits"])
        )
        return loss, {
            "family": float(fam_loss.detach().item()),
            "tag": float(tag_loss.detach().item()),
            "hand_context": float(hand_loss.detach().item()),
            "motion_style": float(motion_style_loss.detach().item()),
            "object_context": float(object_loss.detach().item()),
            "moving": float(mov_loss.detach().item()),
            "stage": float(stage_loss.detach().item()),
            "prototype": float(proto_loss.detach().item()),
            "semantic": float(semantic_loss.detach().item()),
            "adapter": float(adapter_loss.detach().item()),
            "teacher": float(teacher_loss.detach().item()),
            "teacher_metric": float(teacher_metric_loss.detach().item()),
            "distill_logit": float(distill_logit_loss.detach().item()),
            "distill_embedding": float(distill_embedding_loss.detach().item()),
            "distill_contrastive": float(distill_contrastive_loss.detach().item()),
            "relational_distill": float(relational_distill_loss.detach().item()),
            "episodic": float(episodic_loss.detach().item()),
            "action_token": float(action_token_loss.detach().item()),
            "teacher_action_token": float(teacher_action_token_loss.detach().item()),
            "teacher_action_hist": float(teacher_action_hist_loss.detach().item()),
            "action_token_distill": float(action_token_distill_loss.detach().item()),
            "action_hist": float(action_hist_loss.detach().item()),
            "action_hist_distill": float(action_hist_distill_loss.detach().item()),
            "action_hist_contrastive": float(action_hist_contrastive_loss.detach().item()),
            "action_embedding_distill": float(action_embedding_distill_loss.detach().item()),
            "action_embedding_self": float(action_embedding_self_loss.detach().item()),
            "distill_scale": float(distill_scale),
            "clip_consistency": float(clip_consistency.detach().item()),
            "diagnostic": float(diagnostic_loss.detach().item()),
            "stage_scale": float(stage_scale),
        }

    def _train_epoch(self, epoch: int) -> Dict[str, Any]:
        self.model.train()
        if self.train_sampler is not None and hasattr(self.train_sampler, "set_epoch"):
            self.train_sampler.set_epoch(epoch)
        sums = defaultdict(float)
        n = 0
        t0 = time.time()
        for i, batch in enumerate(self.train_loader, start=1):
            if i > self.train_batches_per_epoch:
                break
            batch = self._move(batch)
            self.model.zero_grad(set_to_none=True)
            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    out = self.model(
                        batch["emg_clip"],
                        pose_features=batch.get("program_pose_features"),
                        pose_action_features=batch.get("program_action_features"),
                    )
                    loss, parts = self._compute_loss(out, batch, epoch=epoch)
            else:
                out = self.model(
                    batch["emg_clip"],
                    pose_features=batch.get("program_pose_features"),
                    pose_action_features=batch.get("program_action_features"),
                )
                loss, parts = self._compute_loss(out, batch, epoch=epoch)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()
            grad = nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.grad_clip)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self._update_all_metric_memory(out, batch)
            self.scheduler.step()
            sums["loss"] += float(loss.detach().item())
            sums["grad"] += float(grad.detach().item() if torch.is_tensor(grad) else grad)
            for k, v in parts.items():
                sums[k] += v
            n += 1
            if self.rank == 0 and self.batch_log_every > 0 and i % self.batch_log_every == 0:
                print(f"    train step {i:5d}/{self.train_batches_per_epoch}  loss={sums['loss']/max(n,1):.4f}", flush=True)
        if self.world_size > 1:
            keys = [
                "loss", "grad", "family", "tag", "hand_context", "motion_style", "object_context",
                "moving", "stage", "prototype", "semantic", "adapter", "teacher",
                "teacher_metric", "distill_logit", "distill_embedding", "distill_contrastive", "distill_scale",
                "relational_distill", "episodic",
                "action_token", "teacher_action_token", "teacher_action_hist", "action_token_distill", "action_hist",
                "action_hist_distill", "action_hist_contrastive", "action_embedding_distill", "action_embedding_self",
                "clip_consistency", "diagnostic", "stage_scale"
            ]
            stats = torch.tensor([sums[k] for k in keys] + [float(n)], dtype=torch.float64, device=self.device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            for j, k in enumerate(keys):
                sums[k] = float(stats[j].item())
            n = max(int(stats[-1].item()), 1)
        return {
            "epoch": epoch,
            "loss": sums["loss"] / max(n, 1),
            "family_loss": sums["family"] / max(n, 1),
            "tag_loss": sums["tag"] / max(n, 1),
            "hand_context_loss": sums["hand_context"] / max(n, 1),
            "motion_style_loss": sums["motion_style"] / max(n, 1),
            "object_context_loss": sums["object_context"] / max(n, 1),
            "moving_loss": sums["moving"] / max(n, 1),
            "stage_loss": sums["stage"] / max(n, 1),
            "prototype_loss": sums["prototype"] / max(n, 1),
            "semantic_loss": sums["semantic"] / max(n, 1),
            "adapter_loss": sums["adapter"] / max(n, 1),
            "teacher_loss": sums["teacher"] / max(n, 1),
            "teacher_metric_loss": sums["teacher_metric"] / max(n, 1),
            "distill_logit_loss": sums["distill_logit"] / max(n, 1),
            "distill_embedding_loss": sums["distill_embedding"] / max(n, 1),
            "distill_contrastive_loss": sums["distill_contrastive"] / max(n, 1),
            "relational_distill_loss": sums["relational_distill"] / max(n, 1),
            "episodic_loss": sums["episodic"] / max(n, 1),
            "action_token_loss": sums["action_token"] / max(n, 1),
            "teacher_action_token_loss": sums["teacher_action_token"] / max(n, 1),
            "teacher_action_hist_loss": sums["teacher_action_hist"] / max(n, 1),
            "action_token_distill_loss": sums["action_token_distill"] / max(n, 1),
            "action_hist_loss": sums["action_hist"] / max(n, 1),
            "action_hist_distill_loss": sums["action_hist_distill"] / max(n, 1),
            "action_hist_contrastive_loss": sums["action_hist_contrastive"] / max(n, 1),
            "action_embedding_distill_loss": sums["action_embedding_distill"] / max(n, 1),
            "action_embedding_self_loss": sums["action_embedding_self"] / max(n, 1),
            "distill_scale": sums["distill_scale"] / max(n, 1),
            "clip_consistency_loss": sums["clip_consistency"] / max(n, 1),
            "diagnostic_loss": sums["diagnostic"] / max(n, 1),
            "stage_scale": sums["stage_scale"] / max(n, 1),
            "grad_norm": sums["grad"] / max(n, 1),
            "lr": self.scheduler.get_last_lr()[0],
            "time_s": time.time() - t0,
        }

    @torch.no_grad()
    def _collect(self, loader, max_batches: int = 0) -> Dict[str, Any]:
        self.model.eval()
        pack: Dict[str, List[Any]] = defaultdict(list)
        for i, batch in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
                break
            batch = self._move(batch)
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    out = self.raw_model(
                        batch["emg_clip"],
                        pose_features=batch.get("program_pose_features"),
                        pose_action_features=batch.get("program_action_features"),
                    )
            else:
                out = self.raw_model(
                    batch["emg_clip"],
                    pose_features=batch.get("program_pose_features"),
                    pose_action_features=batch.get("program_action_features"),
                )
            for key in (
                "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
                "object_context_logits", "moving_hand_logits", "stage_logits"
            ):
                if key in out:
                    pack[key].append(out[key].float().cpu().numpy())
            if "stage_semantic_prototypes" in out and not pack.get("stage_semantic_prototypes"):
                pack["stage_semantic_prototypes"].append(out["stage_semantic_prototypes"].float().cpu().numpy())
            if "action_hist" in out:
                hist = out["action_hist"].float()
                pack["action_token_hist"].append(hist.cpu().numpy())
            elif "action_hist_logits" in out:
                hist = torch.softmax(out["action_hist_logits"].float(), dim=-1)
                pack["action_token_hist"].append(hist.cpu().numpy())
            if "action_token_logits" in out:
                action_logits = out["action_token_logits"].float()
                action_probs = torch.softmax(action_logits, dim=-1)
                pack["action_token_seq_hist"].append(
                    action_probs.reshape(action_probs.shape[0], -1, action_probs.shape[-1]).mean(dim=1).cpu().numpy()
                )
                pack["action_token_pred"].append(action_logits.argmax(dim=-1).reshape(-1).cpu().numpy())
            if "program_action_token_label" in batch:
                pack["action_token_ref"].append(batch["program_action_token_label"].reshape(-1).cpu().numpy())
            if "program_action_token_soft" in batch:
                soft = batch["program_action_token_soft"].float()
                pack["action_token_soft_ref_hist"].append(
                    soft.reshape(soft.shape[0], -1, soft.shape[-1]).mean(dim=1).cpu().numpy()
                )
            diag_logits = out.get("clip_diagnostic_logits") if isinstance(out.get("clip_diagnostic_logits"), Mapping) else out.get("diagnostic_logits")
            if isinstance(diag_logits, Mapping):
                for factor, logits in diag_logits.items():
                    pack[f"diag_logits_{factor}"].append(logits.float().reshape(-1, logits.shape[-1]).cpu().numpy())
            for factor, batch_key in _DIAG_BATCH_KEYS.items():
                if batch_key in batch:
                    pack[f"diag_ref_{factor}"].append(batch[batch_key].reshape(-1).cpu().numpy())
            pack["stage_emb"].append(out["embeddings"]["stage"].float().cpu().numpy())
            clip_emb = out.get("clip_embeddings")
            if isinstance(clip_emb, Mapping) and "stage" in clip_emb:
                cemb = clip_emb["stage"].float()
                pack["clip_stage_emb_mean"].append(cemb.mean(dim=1).cpu().numpy())
                pack["clip_stage_emb_std"].append(cemb.std(dim=1, unbiased=False).cpu().numpy())
                bag_w = out.get("bag_weights")
                if torch.is_tensor(bag_w) and bag_w.shape[:2] == cemb.shape[:2]:
                    pack["clip_stage_emb_attn"].append(
                        torch.sum(cemb * bag_w.float().unsqueeze(-1), dim=1).cpu().numpy()
                    )
            teacher = out.get("teacher")
            if isinstance(teacher, Mapping):
                for key in (
                    "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
                    "object_context_logits", "moving_hand_logits", "stage_logits"
                ):
                    if key in teacher:
                        pack[f"teacher_{key}"].append(teacher[key].float().cpu().numpy())
                if "stage_semantic_prototypes" in teacher and not pack.get("teacher_stage_semantic_prototypes"):
                    pack["teacher_stage_semantic_prototypes"].append(
                        teacher["stage_semantic_prototypes"].float().cpu().numpy()
                    )
                pack["teacher_stage_emb"].append(teacher["embeddings"]["stage"].float().cpu().numpy())
                teacher_clip_emb = teacher.get("clip_embeddings")
                if isinstance(teacher_clip_emb, Mapping) and "stage" in teacher_clip_emb:
                    tcemb = teacher_clip_emb["stage"].float()
                    pack["teacher_clip_stage_emb_mean"].append(tcemb.mean(dim=1).cpu().numpy())
                    pack["teacher_clip_stage_emb_std"].append(tcemb.std(dim=1, unbiased=False).cpu().numpy())
                    tbag_w = teacher.get("bag_weights")
                    if torch.is_tensor(tbag_w) and tbag_w.shape[:2] == tcemb.shape[:2]:
                        pack["teacher_clip_stage_emb_attn"].append(
                            torch.sum(tcemb * tbag_w.float().unsqueeze(-1), dim=1).cpu().numpy()
                        )
                if "action_hist" in teacher:
                    pack["teacher_action_token_hist"].append(teacher["action_hist"].float().cpu().numpy())
                elif "action_hist_logits" in teacher:
                    pack["teacher_action_token_hist"].append(
                        torch.softmax(teacher["action_hist_logits"].float(), dim=-1).cpu().numpy()
                    )
                if "action_token_logits" in teacher:
                    tlog = teacher["action_token_logits"].float()
                    tprob = torch.softmax(tlog, dim=-1)
                    pack["teacher_action_token_seq_hist"].append(
                        tprob.reshape(tprob.shape[0], -1, tprob.shape[-1]).mean(dim=1).cpu().numpy()
                    )
                    pack["teacher_action_token_pred"].append(tlog.argmax(dim=-1).reshape(-1).cpu().numpy())
            pack["family"].append(batch["program_family_label"].cpu().numpy())
            pack["tags"].append(batch["program_tag_multi"].float().cpu().numpy())
            if "hand_context_label" in batch:
                pack["hand_context"].append(batch["hand_context_label"].cpu().numpy())
            if "motion_style_label" in batch:
                pack["motion_style"].append(batch["motion_style_label"].cpu().numpy())
            if "object_context_label" in batch:
                pack["object_context"].append(batch["object_context_label"].cpu().numpy())
            pack["moving_hand"].append(batch["moving_hand_label"].cpu().numpy())
            pack["stage"].append(batch["program_stage_label"].cpu().numpy())
            pack["stage_seen"].append(batch["program_stage_seen"].cpu().numpy().astype(bool))
            pack["session_id"].extend(batch["session_id"])
        out = {}
        for key, vals in pack.items():
            if key == "session_id":
                out[key] = vals
            elif key in {"stage_semantic_prototypes", "teacher_stage_semantic_prototypes"}:
                out[key] = vals[0] if vals else np.zeros((0,), dtype=np.float32)
            elif vals:
                out[key] = np.concatenate(vals, axis=0)
            else:
                out[key] = np.zeros((0,), dtype=np.float32)
        return out

    def _metrics_from_pack(self, pack: Mapping[str, Any], split_name: str) -> Dict[str, Any]:
        primary_tag_mask = self.primary_tag_mask.numpy().astype(bool)
        fam_pred = np.asarray(pack["family_logits"]).argmax(axis=1).astype(np.int64)
        mov_pred = np.asarray(pack["moving_hand_logits"]).argmax(axis=1).astype(np.int64)
        stage_pred = np.asarray(pack["stage_logits"]).argmax(axis=1).astype(np.int64)
        tag_pred = (1.0 / (1.0 + np.exp(-np.asarray(pack["tag_logits"]))) >= 0.5).astype(np.float32)
        family = np.asarray(pack["family"], dtype=np.int64)
        moving = np.asarray(pack["moving_hand"], dtype=np.int64)
        stage = np.asarray(pack["stage"], dtype=np.int64)
        tags = np.asarray(pack["tags"], dtype=np.float32)
        seen = np.asarray(pack["stage_seen"], dtype=bool)
        stage_mask = self.train_stage_mask.numpy().astype(bool) if split_name == "held_out_user" else None
        metrics = {
            "n_samples": int(family.shape[0]),
            "family_macro_f1": _macro_f1(fam_pred, family, len(PROGRAM_FAMILIES)),
            "family_accuracy": _accuracy(fam_pred, family),
            "tag_macro_f1": _binary_macro_f1(tag_pred, tags, primary_tag_mask),
            "primitive_macro_f1": _binary_macro_f1(tag_pred, tags, primary_tag_mask),
            "moving_hand_macro_f1": _macro_f1(mov_pred, moving, len(MOVING_HANDS)),
            "moving_hand_accuracy": _accuracy(mov_pred, moving),
            "stage_macro_f1": _macro_f1(stage_pred, stage, len(STAGE_NAMES), stage_mask),
            "stage_accuracy": _accuracy(stage_pred, stage),
            "stage_seen_support_fraction": float(seen.mean()) if seen.size else 0.0,
            "family_confusion": _confusion(fam_pred, family, len(PROGRAM_FAMILIES)),
            "stage_confusion": _confusion(stage_pred, stage, len(STAGE_NAMES)),
        }
        if "hand_context_logits" in pack and "hand_context" in pack and np.asarray(pack["hand_context_logits"]).ndim == 2:
            pred = np.asarray(pack["hand_context_logits"]).argmax(axis=1).astype(np.int64)
            ref = np.asarray(pack["hand_context"], dtype=np.int64)
            metrics["hand_context_macro_f1"] = _macro_f1(pred, ref, len(HAND_CONTEXTS))
            metrics["hand_context_accuracy"] = _accuracy(pred, ref)
        if "motion_style_logits" in pack and "motion_style" in pack and np.asarray(pack["motion_style_logits"]).ndim == 2:
            pred = np.asarray(pack["motion_style_logits"]).argmax(axis=1).astype(np.int64)
            ref = np.asarray(pack["motion_style"], dtype=np.int64)
            metrics["motion_style_macro_f1"] = _macro_f1(pred, ref, len(MOTION_STYLES))
            metrics["motion_style_accuracy"] = _accuracy(pred, ref)
        if "object_context_logits" in pack and "object_context" in pack and np.asarray(pack["object_context_logits"]).ndim == 2:
            pred = np.asarray(pack["object_context_logits"]).argmax(axis=1).astype(np.int64)
            ref = np.asarray(pack["object_context"], dtype=np.int64)
            metrics["object_context_macro_f1"] = _macro_f1(pred, ref, len(OBJECT_CONTEXTS))
            metrics["object_context_accuracy"] = _accuracy(pred, ref)
        diag_scores = []
        diag_detail: Dict[str, float] = {}
        for factor in PROGRAM_KEYS:
            log_key = f"diag_logits_{factor}"
            ref_key = f"diag_ref_{factor}"
            if log_key not in pack or ref_key not in pack:
                continue
            diag_logits = np.asarray(pack[log_key])
            diag_ref = np.asarray(pack[ref_key], dtype=np.int64)
            if diag_logits.ndim != 2 or diag_ref.size == 0:
                continue
            diag_pred = diag_logits.argmax(axis=1).astype(np.int64)
            f1 = _macro_f1(diag_pred, diag_ref, len(VOCAB[factor]))
            diag_detail[f"{factor.lower()}_f1"] = f1
            diag_scores.append(f1)
        if diag_scores:
            metrics["pose_factor_macro_f1"] = float(np.mean(diag_scores))
            metrics["pose_factor_f1"] = diag_detail
        if "action_token_pred" in pack and "action_token_ref" in pack:
            pred = np.asarray(pack["action_token_pred"], dtype=np.int64).reshape(-1)
            ref = np.asarray(pack["action_token_ref"], dtype=np.int64).reshape(-1)
            if pred.size and ref.size and pred.shape[0] == ref.shape[0]:
                metrics["action_token_macro_f1"] = _macro_f1(pred, ref, self.action_token_count)
                metrics["action_token_accuracy"] = _accuracy(pred, ref)
        if "action_token_hist" in pack and "action_token_soft_ref_hist" in pack:
            pred_hist = np.asarray(pack["action_token_hist"], dtype=np.float32)
            ref_hist = np.asarray(pack["action_token_soft_ref_hist"], dtype=np.float32)
            if pred_hist.shape == ref_hist.shape and pred_hist.ndim == 2:
                pred_hist = pred_hist / np.maximum(pred_hist.sum(axis=1, keepdims=True), 1e-8)
                ref_hist = ref_hist / np.maximum(ref_hist.sum(axis=1, keepdims=True), 1e-8)
                kl = ref_hist * (np.log(np.maximum(ref_hist, 1e-8)) - np.log(np.maximum(pred_hist, 1e-8)))
                metrics["action_token_hist_kl"] = float(kl.sum(axis=1).mean())
                metrics["action_token_hist_mse"] = float(((pred_hist - ref_hist) ** 2).mean())
        return metrics

    def _teacher_pack(self, pack: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if "teacher_stage_logits" not in pack or "teacher_stage_emb" not in pack:
            return None
        out: Dict[str, Any] = {
            "session_id": pack.get("session_id", []),
            "family": pack.get("family", np.zeros((0,), dtype=np.int64)),
            "tags": pack.get("tags", np.zeros((0, len(PROGRAM_TAGS)), dtype=np.float32)),
            "hand_context": pack.get("hand_context", np.zeros((0,), dtype=np.int64)),
            "motion_style": pack.get("motion_style", np.zeros((0,), dtype=np.int64)),
            "object_context": pack.get("object_context", np.zeros((0,), dtype=np.int64)),
            "moving_hand": pack.get("moving_hand", np.zeros((0,), dtype=np.int64)),
            "stage": pack.get("stage", np.zeros((0,), dtype=np.int64)),
            "stage_seen": pack.get("stage_seen", np.zeros((0,), dtype=bool)),
            "stage_emb": pack["teacher_stage_emb"],
            "clip_stage_emb_mean": pack.get("teacher_clip_stage_emb_mean", np.zeros((0,), dtype=np.float32)),
            "clip_stage_emb_std": pack.get("teacher_clip_stage_emb_std", np.zeros((0,), dtype=np.float32)),
            "clip_stage_emb_attn": pack.get("teacher_clip_stage_emb_attn", np.zeros((0,), dtype=np.float32)),
            "action_token_hist": pack.get("teacher_action_token_hist", np.zeros((0, self.action_token_count), dtype=np.float32)),
            "action_token_soft_ref_hist": pack.get("action_token_soft_ref_hist", np.zeros((0, self.action_token_count), dtype=np.float32)),
            "action_token_pred": pack.get("teacher_action_token_pred", np.zeros((0,), dtype=np.int64)),
            "action_token_ref": pack.get("action_token_ref", np.zeros((0,), dtype=np.int64)),
        }
        for key in (
            "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
            "object_context_logits", "moving_hand_logits", "stage_logits"
        ):
            tkey = f"teacher_{key}"
            if tkey in pack:
                out[key] = pack[tkey]
        if "teacher_stage_semantic_prototypes" in pack:
            out["stage_semantic_prototypes"] = pack["teacher_stage_semantic_prototypes"]
        return out

    def _eval_split(self, loader, split_name: str) -> Dict[str, Any]:
        clip = self._collect(loader, self.max_eval_batches)
        sess = _aggregate_sessions(clip)
        if "stage_semantic_prototypes" in clip:
            sess["stage_semantic_prototypes"] = clip["stage_semantic_prototypes"]
        semantic_feat = _semantic_feature_matrix(sess)
        views = _fewshot_feature_views(
            np.asarray(sess["stage_emb"]),
            np.asarray(sess["action_token_hist"], dtype=np.float32)
            if "action_token_hist" in sess and np.asarray(sess["action_token_hist"]).ndim == 2
            else None,
            self.action_hist_fewshot_weight,
            semantic_feat=semantic_feat,
            semantic_weight=self.semantic_fewshot_weight,
            clip_stage_emb_mean=np.asarray(sess.get("clip_stage_emb_mean"), dtype=np.float32)
            if "clip_stage_emb_mean" in sess else None,
            clip_stage_emb_std=np.asarray(sess.get("clip_stage_emb_std"), dtype=np.float32)
            if "clip_stage_emb_std" in sess else None,
            clip_stage_emb_attn=np.asarray(sess.get("clip_stage_emb_attn"), dtype=np.float32)
            if "clip_stage_emb_attn" in sess else None,
        )
        official_view_name = self.official_fewshot_view if self.official_fewshot_view in views else "embedding_token_hist"
        stage_emb, feature_blocks = views[official_view_name]
        clip_metrics = self._metrics_from_pack(clip, split_name)
        sess_metrics = self._metrics_from_pack(sess, split_name)
        few = {}
        few_modes: Dict[str, Any] = {}
        sem_proto_raw = np.asarray(sess.get("stage_semantic_prototypes")) if "stage_semantic_prototypes" in sess else None
        sem_proto = sem_proto_raw
        if sem_proto is not None and getattr(sem_proto, "ndim", 0) == 2 and sem_proto.shape[1] != stage_emb.shape[1]:
            sem_proto = None
        for support in self.support_sizes:
            few[str(support)] = _fewshot_stage_summary(
                stage_emb,
                np.asarray(sess["stage"], dtype=np.int64),
                sess["session_id"],
                support,
                self.fewshot_seeds,
                support_mode=self.fewshot_support_mode,
                stage_logits=np.asarray(sess["stage_logits"]),
                semantic_prototypes=sem_proto,
                adapter_cfg=self.adapter_eval_cfg,
                feature_blocks=feature_blocks,
            )
        for mode, (mode_emb, mode_blocks) in views.items():
            mode_sem = (
                sem_proto_raw
                if mode == "embedding"
                and sem_proto_raw is not None
                and getattr(sem_proto_raw, "ndim", 0) == 2
                and sem_proto_raw.shape[1] == mode_emb.shape[1]
                else None
            )
            few_modes[mode] = {
                str(support): _fewshot_stage_summary(
                    mode_emb,
                    np.asarray(sess["stage"], dtype=np.int64),
                    sess["session_id"],
                    support,
                    self.fewshot_seeds,
                    support_mode=self.fewshot_support_mode,
                    stage_logits=np.asarray(sess["stage_logits"]),
                    semantic_prototypes=mode_sem,
                    adapter_cfg=self.adapter_eval_cfg,
                    feature_blocks=mode_blocks,
                )
                for support in self.support_sizes
            }
        result = {
            "clip": clip_metrics,
            "session": sess_metrics,
            "few_shot_stage": few,
            "few_shot_feature_modes": few_modes,
            "official_fewshot_feature_view": official_view_name,
        }
        teacher_clip = self._teacher_pack(clip)
        if teacher_clip is not None:
            teacher_sess = _aggregate_sessions(teacher_clip)
            if "stage_semantic_prototypes" in teacher_clip:
                teacher_sess["stage_semantic_prototypes"] = teacher_clip["stage_semantic_prototypes"]
            teacher_semantic_feat = _semantic_feature_matrix(teacher_sess)
            teacher_views = _fewshot_feature_views(
                np.asarray(teacher_sess["stage_emb"]),
                np.asarray(teacher_sess["action_token_hist"], dtype=np.float32)
                if "action_token_hist" in teacher_sess and np.asarray(teacher_sess["action_token_hist"]).ndim == 2
                else None,
                self.action_hist_fewshot_weight,
                semantic_feat=teacher_semantic_feat,
                semantic_weight=self.semantic_fewshot_weight,
                clip_stage_emb_mean=np.asarray(teacher_sess.get("clip_stage_emb_mean"), dtype=np.float32)
                if "clip_stage_emb_mean" in teacher_sess else None,
                clip_stage_emb_std=np.asarray(teacher_sess.get("clip_stage_emb_std"), dtype=np.float32)
                if "clip_stage_emb_std" in teacher_sess else None,
                clip_stage_emb_attn=np.asarray(teacher_sess.get("clip_stage_emb_attn"), dtype=np.float32)
                if "clip_stage_emb_attn" in teacher_sess else None,
            )
            teacher_official_view_name = self.official_fewshot_view if self.official_fewshot_view in teacher_views else "embedding_token_hist"
            teacher_stage_emb, teacher_blocks = teacher_views[teacher_official_view_name]
            teacher_few = {}
            teacher_few_modes: Dict[str, Any] = {}
            teacher_sem_proto_raw = (
                np.asarray(teacher_sess.get("stage_semantic_prototypes"))
                if "stage_semantic_prototypes" in teacher_sess else None
            )
            teacher_sem_proto = teacher_sem_proto_raw
            if (
                teacher_sem_proto is not None
                and getattr(teacher_sem_proto, "ndim", 0) == 2
                and teacher_sem_proto.shape[1] != teacher_stage_emb.shape[1]
            ):
                teacher_sem_proto = None
            for support in self.support_sizes:
                teacher_few[str(support)] = _fewshot_stage_summary(
                    teacher_stage_emb,
                    np.asarray(teacher_sess["stage"], dtype=np.int64),
                    teacher_sess["session_id"],
                    support,
                    self.fewshot_seeds,
                    support_mode=self.fewshot_support_mode,
                    stage_logits=np.asarray(teacher_sess["stage_logits"]),
                    semantic_prototypes=teacher_sem_proto,
                    adapter_cfg=self.adapter_eval_cfg,
                    feature_blocks=teacher_blocks,
                )
            for mode, (mode_emb, mode_blocks) in teacher_views.items():
                mode_sem = (
                    teacher_sem_proto_raw
                    if mode == "embedding"
                    and teacher_sem_proto_raw is not None
                    and getattr(teacher_sem_proto_raw, "ndim", 0) == 2
                    and teacher_sem_proto_raw.shape[1] == mode_emb.shape[1]
                    else None
                )
                teacher_few_modes[mode] = {
                    str(support): _fewshot_stage_summary(
                        mode_emb,
                        np.asarray(teacher_sess["stage"], dtype=np.int64),
                        teacher_sess["session_id"],
                        support,
                        self.fewshot_seeds,
                        support_mode=self.fewshot_support_mode,
                        stage_logits=np.asarray(teacher_sess["stage_logits"]),
                        semantic_prototypes=mode_sem,
                        adapter_cfg=self.adapter_eval_cfg,
                        feature_blocks=mode_blocks,
                    )
                    for support in self.support_sizes
                }
            result["teacher"] = {
                "clip": self._metrics_from_pack(teacher_clip, split_name),
                "session": self._metrics_from_pack(teacher_sess, split_name),
                "few_shot_stage": teacher_few,
                "few_shot_feature_modes": teacher_few_modes,
                "official_fewshot_feature_view": teacher_official_view_name,
            }
            student_emb = np.asarray(sess.get("stage_emb"), dtype=np.float32)
            teacher_emb = np.asarray(teacher_sess.get("stage_emb"), dtype=np.float32)
            if student_emb.shape == teacher_emb.shape and student_emb.ndim == 2 and student_emb.shape[0] > 0:
                s = _safe_l2_rows(student_emb)
                t = _safe_l2_rows(teacher_emb)
                result["student_teacher_alignment"] = {
                    "stage_embedding_cosine": float((s * t).sum(axis=1).mean()),
                }
            student_hist = np.asarray(sess.get("action_token_hist"), dtype=np.float32)
            teacher_hist = np.asarray(teacher_sess.get("action_token_hist"), dtype=np.float32)
            if student_hist.shape == teacher_hist.shape and student_hist.ndim == 2 and student_hist.shape[0] > 0:
                sh = student_hist / np.maximum(student_hist.sum(axis=1, keepdims=True), 1e-8)
                th = teacher_hist / np.maximum(teacher_hist.sum(axis=1, keepdims=True), 1e-8)
                kl = th * (np.log(np.maximum(th, 1e-8)) - np.log(np.maximum(sh, 1e-8)))
                result.setdefault("student_teacher_alignment", {})["action_hist_kl"] = float(kl.sum(axis=1).mean())
        return result

    def _eval_all(self) -> Tuple[Dict[str, Any], float]:
        out = {name: self._eval_split(loader, name) for name, loader in self.val_loaders.items()}
        score_key = str(self.score_support)
        huser = float(out.get("held_out_user", {}).get("session", {}).get("stage_macro_f1", 0.0))
        hstage_few = out.get("held_out_stage", {}).get("few_shot_stage", {}).get(score_key, {})
        huser_stage_few = out.get("held_out_user_stage", {}).get("few_shot_stage", {}).get(score_key, {})
        hstage_score = float(hstage_few.get("ridge_stage_macro_f1", hstage_few.get("stage_macro_f1", 0.0)))
        huser_stage_score = float(huser_stage_few.get("ridge_stage_macro_f1", huser_stage_few.get("stage_macro_f1", 0.0)))
        teacher_gap_vals = []
        for split_name, student_score in (
            ("held_out_stage", hstage_score),
            ("held_out_user_stage", huser_stage_score),
        ):
            teacher_score = float(
                out.get(split_name, {}).get("teacher", {}).get("few_shot_stage", {}).get(score_key, {}).get(
                    "ridge_stage_macro_f1", 0.0
                )
            )
            if teacher_score > 1e-6:
                teacher_gap_vals.append(min(max(float(student_score) / teacher_score, 0.0), 1.0))
        teacher_gap_score = float(np.mean(teacher_gap_vals)) if teacher_gap_vals else 0.0
        score = 0.25 * huser + 0.35 * hstage_score + 0.35 * huser_stage_score + 0.05 * teacher_gap_score
        return out, float(score)

    def _teacher_token_losses(self, teacher: Mapping[str, Any], batch: Mapping[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = teacher["stage_logits"].sum() * 0.0
        token_loss = zero
        hist_loss = zero
        if "program_action_token_label" in batch and "action_token_logits" in teacher:
            action_ref = batch["program_action_token_label"].to(torch.long)
            logits = teacher["action_token_logits"]
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_ref = action_ref.reshape(-1)
            hard = F.cross_entropy(flat_logits, flat_ref, weight=self.action_token_weights.to(self.device))
            soft_ref = batch.get("program_action_token_soft")
            if torch.is_tensor(soft_ref):
                soft_ref = soft_ref.to(device=logits.device, dtype=logits.dtype)
                soft = self._soft_token_ce(flat_logits, soft_ref.reshape(-1, soft_ref.shape[-1]))
            else:
                soft = hard
            token_loss = self.action_token_hard_weight * hard + self.action_token_soft_weight * soft
        pred_hist = self._predicted_action_hist(teacher)
        ref_hist = self._target_action_hist(batch, teacher["stage_logits"].dtype, teacher["stage_logits"].device)
        if pred_hist is not None and ref_hist is not None:
            hist_loss = self._hist_kl(pred_hist, ref_hist) + F.mse_loss(pred_hist, ref_hist)
        return token_loss, hist_loss

    def _zero_all_tensors(self, value: Any) -> Optional[torch.Tensor]:
        """Return a graph-connected zero that touches every tensor in value.

        Teacher pretraining intentionally updates only the pose teacher, but
        the forward pass still returns student tensors because the main model is
        DDP-wrapped. Touching all returned tensors with a zero coefficient keeps
        DDP reduction bookkeeping complete without changing the teacher loss.
        """
        total: Optional[torch.Tensor] = None

        def add(tensor: torch.Tensor) -> None:
            nonlocal total
            term = tensor.sum() * 0.0
            total = term if total is None else total + term

        def visit(obj: Any) -> None:
            if torch.is_tensor(obj):
                if obj.requires_grad:
                    add(obj)
            elif isinstance(obj, Mapping):
                for child in obj.values():
                    visit(child)
            elif isinstance(obj, (list, tuple)):
                for child in obj:
                    visit(child)

        visit(value)
        return total

    def _frozen_teacher_param_zero(self, reference: torch.Tensor) -> torch.Tensor:
        """Graph-connected zero for frozen pose-teacher parameters.

        Student training uses the teacher under ``torch.no_grad()`` but the
        teacher lives inside the DDP-wrapped module. Keeping a zero-gradient
        edge to every teacher parameter prevents DDP from waiting for missing
        reductions while the student optimizer still excludes those parameters.
        """
        teacher = getattr(self.raw_model, "pose_teacher", None)
        if teacher is None or not bool(getattr(self.raw_model, "pose_teacher_frozen", False)):
            return reference.sum() * 0.0
        total: Optional[torch.Tensor] = None
        for param in teacher.parameters():
            if not param.requires_grad:
                continue
            term = param.sum() * 0.0
            total = term if total is None else total + term
        return total if total is not None else reference.sum() * 0.0

    def _pose_teacher_loss(self, out: Mapping[str, Any], batch: Mapping[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        teacher = out.get("teacher")
        if not isinstance(teacher, Mapping):
            raise RuntimeError("Pose teacher forward output is missing; cannot run teacher pretraining.")
        supervised = self._program_supervised_loss(teacher, batch, stage_scale=1.0)
        metric = self._teacher_metric_loss(teacher, batch)
        token, hist = self._teacher_token_losses(teacher, batch)
        student_zero = self._zero_all_tensors(out)
        if student_zero is None:
            student_zero = teacher["stage_logits"].sum() * 0.0
        loss = student_zero + supervised + self.teacher_metric_loss_weight * metric
        loss = loss + self.action_token_loss_weight * token + self.action_hist_loss_weight * hist
        return loss, {
            "teacher_supervised": float(supervised.detach().item()),
            "teacher_metric": float(metric.detach().item()),
            "teacher_action_token": float(token.detach().item()),
            "teacher_action_hist": float(hist.detach().item()),
        }

    def _teacher_train_epoch(self, epoch: int, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        self.model.train()
        if hasattr(self.raw_model, "set_pose_teacher_frozen"):
            self.raw_model.set_pose_teacher_frozen(False)
        if self.train_sampler is not None and hasattr(self.train_sampler, "set_epoch"):
            self.train_sampler.set_epoch(10_000 + epoch)
        sums = defaultdict(float)
        n = 0
        t0 = time.time()
        for i, batch in enumerate(self.train_loader, start=1):
            if i > self.train_batches_per_epoch:
                break
            batch = self._move(batch)
            self.model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    out = self.model(
                        batch["emg_clip"],
                        pose_features=batch.get("program_pose_features"),
                        pose_action_features=batch.get("program_action_features"),
                    )
                    loss, parts = self._pose_teacher_loss(out, batch)
            else:
                out = self.model(
                    batch["emg_clip"],
                    pose_features=batch.get("program_pose_features"),
                    pose_action_features=batch.get("program_action_features"),
                )
                loss, parts = self._pose_teacher_loss(out, batch)
            loss.backward()
            teacher_params = [p for p in self.raw_model.pose_teacher.parameters() if p.requires_grad]
            grad = nn.utils.clip_grad_norm_(teacher_params, self.grad_clip) if teacher_params else torch.tensor(0.0)
            optimizer.step()
            sums["loss"] += float(loss.detach().item())
            sums["grad"] += float(grad.detach().item() if torch.is_tensor(grad) else grad)
            for key, value in parts.items():
                sums[key] += value
            n += 1
            if self.rank == 0 and self.batch_log_every > 0 and i % self.batch_log_every == 0:
                print(f"    teacher step {i:5d}/{self.train_batches_per_epoch}  loss={sums['loss']/max(n,1):.4f}", flush=True)
        if self.world_size > 1:
            keys = ["loss", "grad", "teacher_supervised", "teacher_metric", "teacher_action_token", "teacher_action_hist"]
            stats = torch.tensor([sums[k] for k in keys] + [float(n)], dtype=torch.float64, device=self.device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            for j, key in enumerate(keys):
                sums[key] = float(stats[j].item())
            n = max(int(stats[-1].item()), 1)
        return {
            "loss": sums["loss"] / max(n, 1),
            "teacher_supervised": sums["teacher_supervised"] / max(n, 1),
            "teacher_metric": sums["teacher_metric"] / max(n, 1),
            "teacher_action_token": sums["teacher_action_token"] / max(n, 1),
            "teacher_action_hist": sums["teacher_action_hist"] / max(n, 1),
            "grad_norm": sums["grad"] / max(n, 1),
            "time_s": time.time() - t0,
        }

    def _save_pose_teacher(self, epoch: int, metrics: Mapping[str, Any]) -> None:
        if self.rank != 0 or self.raw_model.pose_teacher is None:
            return
        payload = {
            "epoch": int(epoch),
            "pose_teacher_state": self.raw_model.pose_teacher_state_dict(),
            "metrics": dict(metrics),
            "config_phase": self.cfg.get("phase", "program_intent_v5"),
        }
        torch.save(payload, self.teacher_checkpoint_path)
        print(f"  Saved pose teacher -> {self.teacher_checkpoint_path}  (score={float(metrics.get('teacher_score', 0.0)):.3f})")

    def _load_pose_teacher(self) -> bool:
        if self.raw_model.pose_teacher is None or not os.path.exists(self.teacher_checkpoint_path):
            return False
        ckpt = torch.load(self.teacher_checkpoint_path, map_location=self.device, weights_only=False)
        state = ckpt.get("pose_teacher_state", ckpt.get("model_state", ckpt))
        missing, unexpected = self.raw_model.load_pose_teacher_state_dict(state, strict=False)
        if self.rank == 0:
            print(
                f"  Loaded frozen pose teacher from {self.teacher_checkpoint_path} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )
        return True

    def _teacher_eval_score(self, eval_result: Mapping[str, Any]) -> Tuple[float, Dict[str, float]]:
        key = str(self.teacher_score_support)
        huser = float(eval_result.get("held_out_user", {}).get("teacher", {}).get("session", {}).get("stage_macro_f1", 0.0))
        hstage = float(
            eval_result.get("held_out_stage", {}).get("teacher", {}).get("few_shot_stage", {}).get(key, {}).get(
                "ridge_stage_macro_f1", 0.0
            )
        )
        huser_stage = float(
            eval_result.get("held_out_user_stage", {}).get("teacher", {}).get("few_shot_stage", {}).get(key, {}).get(
                "ridge_stage_macro_f1", 0.0
            )
        )
        score = 0.25 * huser + 0.35 * hstage + 0.40 * huser_stage
        return float(score), {
            "held_out_user_stage_f1": huser,
            "held_out_stage_ridge_f1": hstage,
            "held_out_user_stage_ridge_f1": huser_stage,
        }

    def _ddp_barrier(self) -> None:
        if self.world_size <= 1:
            return
        if self._barrier_device_ids is not None:
            dist.barrier(device_ids=self._barrier_device_ids)
        else:
            dist.barrier()

    def _prepare_frozen_pose_teacher(self) -> bool:
        if self.raw_model.pose_teacher is None:
            return True
        if self.start_epoch > 1:
            if self.freeze_pose_teacher_for_student and hasattr(self.raw_model, "set_pose_teacher_frozen"):
                self.raw_model.set_pose_teacher_frozen(True)
                self._rebuild_student_optimizer()
            return True

        loaded = False
        if not self.rebuild_pose_teacher:
            loaded = self._load_pose_teacher()
        if not loaded and self.teacher_pretrain_epochs > 0:
            if self.rank == 0:
                print("\n==============================================================")
                print("  Stage A: training standalone frozen pose-program teacher")
                print(f"  Teacher epochs: {self.teacher_pretrain_epochs}")
                print(f"  Teacher ckpt  : {self.teacher_checkpoint_path}")
                print("==============================================================\n")
            if hasattr(self.raw_model, "set_pose_teacher_frozen"):
                self.raw_model.set_pose_teacher_frozen(False)
            teacher_optimizer = AdamW(
                [p for p in self.raw_model.pose_teacher.parameters() if p.requires_grad],
                lr=self.teacher_pretrain_lr,
                weight_decay=self.weight_decay,
            )
            best_teacher = -1.0
            for epoch in range(1, self.teacher_pretrain_epochs + 1):
                metrics = self._teacher_train_epoch(epoch, teacher_optimizer)
                if self.rank == 0:
                    print(
                        f"Teacher epoch {epoch:3d}/{self.teacher_pretrain_epochs}  "
                        f"loss={metrics['loss']:.4f} sup={metrics['teacher_supervised']:.4f} "
                        f"metric={metrics['teacher_metric']:.4f} tok={metrics['teacher_action_token']:.4f}/"
                        f"{metrics['teacher_action_hist']:.4f} grad={metrics['grad_norm']:.2f} "
                        f"({metrics['time_s']:.0f}s)"
                    )
                    if self.val_loaders and (epoch == self.teacher_pretrain_epochs or epoch % max(self.eval_every, 1) == 0):
                        eval_result, _ = self._eval_all()
                        teacher_score, teacher_summary = self._teacher_eval_score(eval_result)
                        print(
                            f"  Teacher eval score={teacher_score:.3f}  "
                            f"huser={teacher_summary['held_out_user_stage_f1']:.3f} "
                            f"hstage@{self.teacher_score_support}={teacher_summary['held_out_stage_ridge_f1']:.3f} "
                            f"huser_stage@{self.teacher_score_support}={teacher_summary['held_out_user_stage_ridge_f1']:.3f}"
                        )
                        if teacher_score > best_teacher:
                            best_teacher = teacher_score
                            self._save_pose_teacher(epoch, {"teacher_score": teacher_score, **teacher_summary})
                self._ddp_barrier()
            self._ddp_barrier()
            loaded = self._load_pose_teacher()
        elif not loaded:
            loaded = self._load_pose_teacher()

        if self.world_size > 1:
            flag = torch.tensor([1 if loaded else 0], dtype=torch.int32, device=self.device)
            dist.broadcast(flag, src=0)
            loaded = bool(flag.item())
            if loaded and self.rank != 0:
                loaded = self._load_pose_teacher()
        if not loaded:
            self._write_diagnosis("pose_teacher_checkpoint_missing", 0, {"path": self.teacher_checkpoint_path})
            return False

        if hasattr(self.raw_model, "set_pose_teacher_frozen"):
            self.raw_model.set_pose_teacher_frozen(self.freeze_pose_teacher_for_student)
        self._rebuild_student_optimizer()

        if self.enable_teacher_gates and self.rank == 0 and self.val_loaders:
            eval_result, _ = self._eval_all()
            teacher_score, teacher_summary = self._teacher_eval_score(eval_result)
            if (
                teacher_summary["held_out_stage_ridge_f1"] < self.min_teacher_hstage_ridge_f1
                or teacher_summary["held_out_user_stage_ridge_f1"] < self.min_teacher_huser_stage_ridge_f1
            ):
                self._write_diagnosis(
                    "frozen_pose_teacher_gate_failed",
                    0,
                    {"teacher_score": teacher_score, "teacher_summary": teacher_summary, "eval": eval_result},
                )
                ok = False
            else:
                ok = True
        else:
            ok = True
        if self.world_size > 1:
            flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=self.device)
            dist.broadcast(flag, src=0)
            ok = bool(flag.item())
        return ok

    def _save_checkpoint(self, name: str, epoch: int, metrics: Mapping[str, Any]):
        if self.rank != 0:
            return
        path = os.path.join(self.save_dir, f"{name}.pt")
        payload = {
            "epoch": epoch,
            "model_state": self.raw_model.state_dict(),
            "encoder": self.raw_model.encoder.state_dict() if hasattr(self.raw_model, "encoder") else {},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "metrics": dict(metrics),
            "best_score": self.best_score,
            "best_seen_score": self.best_seen_score,
            "best_fewshot_ridge_score": self.best_fewshot_ridge_score,
            "best_hstage_ridge_score": self._best_hstage_ridge_score,
            "best_huser_stage_ridge_score": self._best_huser_stage_ridge_score,
        }
        torch.save(payload, path)
        print(f"  Saved -> {path}  (epoch={epoch}, score={float(metrics.get('checkpoint_score', 0.0)):.3f})")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        current = self.raw_model.state_dict()
        compatible = {k: v for k, v in state.items() if k in current and tuple(v.shape) == tuple(current[k].shape)}
        self.raw_model.load_state_dict(compatible, strict=False)
        if self.rank == 0 and len(compatible) != len(state):
            print(f"  [WARN] Loaded {len(compatible)}/{len(state)} compatible tensors from {path}")
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                pass
        if "scheduler" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
            except Exception:
                pass
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.best_score = float(ckpt.get("best_score", -1.0))
        self.best_seen_score = float(ckpt.get("best_seen_score", -1.0))
        self.best_fewshot_ridge_score = float(ckpt.get("best_fewshot_ridge_score", -1.0))
        self._best_hstage_ridge_score = float(ckpt.get("best_hstage_ridge_score", -1.0))
        self._best_huser_stage_ridge_score = float(ckpt.get("best_huser_stage_ridge_score", -1.0))

    def _write_diagnosis(self, reason: str, epoch: int, eval_result: Mapping[str, Any]):
        if self.rank != 0:
            return
        path = os.path.join(self.save_dir, "program_diagnosis.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"reason": reason, "epoch": epoch, "eval": eval_result}, f, indent=2)
        print(f"  Wrote diagnosis -> {path}")

    def _print_eval(self, epoch: int, eval_result: Mapping[str, Any], score: float):
        print(f"\n  Program eval epoch {epoch}")
        few_label = f"Ridge{self.score_support}"
        print(f"  {'Split':<24s} {'SessStage':>9s} {'SessFam':>8s} {'SessPrim':>8s} {few_label:>8s} {'Adapter':>8s} {'ClpStage':>8s}")
        print("  " + "-" * 85)
        for name, item in eval_result.items():
            sess = item["session"]
            clip = item["clip"]
            few = item["few_shot_stage"].get(str(self.score_support), {})
            print(
                f"  {name:<24s} {sess['stage_macro_f1']:9.3f} {sess['family_macro_f1']:8.3f} "
                f"{sess['tag_macro_f1']:8.3f} {float(few.get('ridge_stage_macro_f1', few.get('stage_macro_f1', 0.0))):8.3f} "
                f"{float(few.get('adapter_inductive_stage_macro_f1', 0.0)):8.3f} "
                f"{clip['stage_macro_f1']:8.3f}"
            )
        print(f"  {'Checkpoint score':<24s} {score:9.3f}\n")

    def run(self):
        if self.rank == 0:
            print("\n==============================================================")
            print("  Training: program_intent_v5 pose-token distilled session program model")
            print(f"  Epochs     : {self.start_epoch} -> {self.epochs}")
            print(f"  Train steps: {self.train_batches_per_epoch} / epoch / GPU")
            print(f"  Save dir   : {self.save_dir}")
            print("==============================================================\n")
        self._fit_weights()
        if not self._prepare_frozen_pose_teacher():
            if self.rank == 0:
                print("  Stopping before EMG student training because the frozen pose teacher gate failed.")
            return

        stop = False
        for epoch in range(self.start_epoch, self.epochs + 1):
            metrics = self._train_epoch(epoch)
            self.history.append(metrics)
            if self.rank == 0:
                print(
                    f"Epoch {epoch:3d}/{self.epochs}  loss={metrics['loss']:.4f}  "
                    f"fam={metrics['family_loss']:.4f} tag={metrics['tag_loss']:.4f} "
                    f"ctx={metrics['hand_context_loss']:.4f}/{metrics['motion_style_loss']:.4f}/{metrics['object_context_loss']:.4f} "
                    f"stage={metrics['stage_loss']:.4f} proto={metrics['prototype_loss']:.4f} "
                    f"sem={metrics['semantic_loss']:.4f} adapt={metrics['adapter_loss']:.4f} "
                    f"teach={metrics['teacher_loss']:.4f}/{metrics['teacher_metric_loss']:.4f} "
                    f"dist={metrics['distill_logit_loss']:.4f}/{metrics['distill_embedding_loss']:.4f} "
                    f"rel/epi={metrics['relational_distill_loss']:.4f}/{metrics['episodic_loss']:.4f} "
                    f"tok={metrics['action_token_loss']:.4f}/{metrics['action_token_distill_loss']:.4f}/"
                    f"{metrics['action_hist_loss']:.4f}/{metrics['action_hist_contrastive_loss']:.4f}/"
                    f"{metrics['action_embedding_self_loss']:.4f} "
                    f"clip={metrics['clip_consistency_loss']:.4f} "
                    f"diag={metrics['diagnostic_loss']:.4f} "
                    f"stage×={metrics['stage_scale']:.2f} "
                    f"lr={metrics['lr']:.2e} ({metrics['time_s']:.0f}s)"
                )
                self._save_checkpoint("latest", epoch, {"checkpoint_score": self.best_score})
                if (
                    self.enable_metric_zero_gate
                    and epoch >= self.metric_zero_gate_epoch
                    and float(metrics.get("prototype_loss", 0.0)) <= self.min_metric_loss
                ):
                    self._write_diagnosis("metric_loss_zero_or_nonfunctional", epoch, {"train": metrics})
                    stop = True

            if self.rank == 0 and epoch >= self.eval_start_epoch and epoch % self.eval_every == 0:
                eval_result, score = self._eval_all()
                self._print_eval(epoch, eval_result, score)
                record = {"epoch": epoch, "checkpoint_score": score, "splits": eval_result}
                self.history[-1]["eval"] = eval_result
                self.history[-1]["checkpoint_score"] = score
                with open(os.path.join(self.save_dir, "eval_results.json"), "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2)
                with open(os.path.join(self.save_dir, "history.json"), "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2)
                with open(os.path.join(self.save_dir, "session_bag_history.json"), "w", encoding="utf-8") as f:
                    json.dump(self.history, f, indent=2)
                fewshot_curves = {
                    split: {
                        "official": item.get("few_shot_stage", {}),
                        "feature_modes": item.get("few_shot_feature_modes", {}),
                    }
                    for split, item in eval_result.items()
                }
                with open(os.path.join(self.save_dir, "fewshot_curves.json"), "w", encoding="utf-8") as f:
                    json.dump({"epoch": epoch, "splits": fewshot_curves}, f, indent=2)
                teacher_diag = {
                    split: item.get("teacher", {})
                    for split, item in eval_result.items()
                    if "teacher" in item
                }
                if teacher_diag:
                    with open(os.path.join(self.save_dir, "teacher_student_diagnostics.json"), "w", encoding="utf-8") as f:
                        json.dump({"epoch": epoch, "splits": teacher_diag}, f, indent=2)
                token_diag = {
                    split: {
                        "clip": {
                            k: v for k, v in item.get("clip", {}).items()
                            if k.startswith("action_token_")
                        },
                        "session": {
                            k: v for k, v in item.get("session", {}).items()
                            if k.startswith("action_token_")
                        },
                        "teacher": {
                            "clip": {
                                k: v for k, v in item.get("teacher", {}).get("clip", {}).items()
                                if k.startswith("action_token_")
                            },
                            "session": {
                                k: v for k, v in item.get("teacher", {}).get("session", {}).items()
                                if k.startswith("action_token_")
                            },
                        } if "teacher" in item else {},
                    }
                    for split, item in eval_result.items()
                }
                with open(os.path.join(self.save_dir, "pose_token_diagnostics.json"), "w", encoding="utf-8") as f:
                    json.dump({"epoch": epoch, "splits": token_diag}, f, indent=2)
                score_key = str(self.score_support)
                seen_score = float(eval_result.get("held_out_user", {}).get("session", {}).get("stage_macro_f1", 0.0))
                hstage_ridge = float(
                    eval_result.get("held_out_stage", {}).get("few_shot_stage", {}).get(score_key, {}).get(
                        "ridge_stage_macro_f1", 0.0
                    )
                )
                huser_stage_ridge = float(
                    eval_result.get("held_out_user_stage", {}).get("few_shot_stage", {}).get(score_key, {}).get(
                        "ridge_stage_macro_f1", 0.0
                    )
                )
                fewshot_ridge_score = 0.55 * hstage_ridge + 0.45 * huser_stage_ridge
                token_vals = [
                    float(item.get("clip", {}).get("action_token_macro_f1", 0.0))
                    for item in eval_result.values()
                    if isinstance(item, Mapping)
                ]
                token_mean = float(np.mean(token_vals)) if token_vals else 0.0
                if (
                    not self._action_gate_written
                    and epoch >= self.action_min_f1_epoch
                    and token_mean < self.action_min_f1
                ):
                    self._write_diagnosis(
                        "action_token_f1_below_repaired_v5_target",
                        epoch,
                        {"token_macro_f1_mean": token_mean, "eval": eval_result},
                    )
                    self._action_gate_written = True
                if score > self.best_score:
                    self.best_score = score
                    self._bad_eval_count = 0
                    self._save_checkpoint("best_f1", epoch, {"checkpoint_score": score})
                else:
                    self._bad_eval_count += 1
                    if self.early_stop_patience > 0 and self._bad_eval_count >= self.early_stop_patience:
                        self._write_diagnosis("early_stop_patience_reached", epoch, eval_result)
                        stop = True
                if seen_score > self.best_seen_score:
                    self.best_seen_score = seen_score
                    self._save_checkpoint("best_seen", epoch, {"checkpoint_score": seen_score})
                if fewshot_ridge_score > self.best_fewshot_ridge_score:
                    self.best_fewshot_ridge_score = fewshot_ridge_score
                    self._save_checkpoint("best_fewshot_ridge", epoch, {"checkpoint_score": fewshot_ridge_score})
                if self.hard_split_stop_rounds > 0 and epoch >= self.hard_split_stop_epoch:
                    improved_hstage = hstage_ridge > self._best_hstage_ridge_score + 1e-6
                    improved_huser_stage = huser_stage_ridge > self._best_huser_stage_ridge_score + 1e-6
                    self._best_hstage_ridge_score = max(self._best_hstage_ridge_score, hstage_ridge)
                    self._best_huser_stage_ridge_score = max(self._best_huser_stage_ridge_score, huser_stage_ridge)
                    if not improved_hstage and not improved_huser_stage:
                        self._bad_hard_split_count += 1
                    else:
                        self._bad_hard_split_count = 0
                    if self._bad_hard_split_count >= self.hard_split_stop_rounds:
                        self._write_diagnosis(
                            "hard_split_ridge_not_improving",
                            epoch,
                            {
                                "held_out_stage_ridge": hstage_ridge,
                                "held_out_user_stage_ridge": huser_stage_ridge,
                                "best_held_out_stage_ridge": self._best_hstage_ridge_score,
                                "best_held_out_user_stage_ridge": self._best_huser_stage_ridge_score,
                                "eval": eval_result,
                            },
                        )
                        stop = True

                if self.enable_hard_gates and epoch >= self.hard_gate_epoch:
                    huser = eval_result.get("held_out_user", {}).get("session", {}).get("stage_macro_f1", 0.0)
                    few_key = str(self.score_support)
                    hstage_few = eval_result.get("held_out_stage", {}).get("few_shot_stage", {}).get(few_key, {})
                    huser_stage_few = eval_result.get("held_out_user_stage", {}).get("few_shot_stage", {}).get(few_key, {})
                    teacher_huser = eval_result.get("held_out_user", {}).get("teacher", {}).get("session", {}).get("stage_macro_f1", 1.0)
                    teacher_hstage_few = eval_result.get("held_out_stage", {}).get("teacher", {}).get("few_shot_stage", {}).get(few_key, {}).get("stage_macro_f1", 1.0)
                    if huser < self.min_seen_stage_f1:
                        self._write_diagnosis("held_out_user_seen_stage_gate_failed", epoch, eval_result)
                        stop = True
                    elif teacher_huser < self.min_teacher_huser_stage_f1:
                        self._write_diagnosis("pose_teacher_held_out_user_gate_failed", epoch, eval_result)
                        stop = True
                    elif teacher_hstage_few < self.min_teacher_hstage_fewshot_f1:
                        self._write_diagnosis("pose_teacher_held_out_stage_fewshot_gate_failed", epoch, eval_result)
                        stop = True
                    elif float(hstage_few.get("stage_macro_f1", 0.0)) < self.min_fewshot_stage_f1:
                        self._write_diagnosis("held_out_stage_fewshot_gate_failed", epoch, eval_result)
                        stop = True
                    elif float(huser_stage_few.get("stage_macro_f1", 0.0)) < self.min_user_stage_fewshot_f1:
                        self._write_diagnosis("held_out_user_stage_fewshot_gate_failed", epoch, eval_result)
                        stop = True
            if self.world_size > 1:
                flag = torch.tensor([1 if stop else 0], dtype=torch.int32, device=self.device)
                dist.broadcast(flag, src=0)
                stop = bool(flag.item())
            if stop:
                break


__all__ = [
    "ProgramTrainer",
    "_support_query_by_stage",
    "_support_query_by_stage_sessions_per_class",
    "_prototype_stage_f1",
    "_fewshot_stage_summary",
]
