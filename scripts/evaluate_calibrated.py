"""Few-shot calibrated evaluation for hierarchical EMG intent.

This script reports three protocols per held-out split:
  * zero_shot_direct: raw factor logits, no held-out calibration.
  * zero_shot_state: raw hierarchical/primitive state decoded to factors.
  * calibrated_state: affine state calibration fit on support windows,
    evaluated only on disjoint query windows.
  * calibrated_logits: class-prior + temperature calibration fit on support.
  * calibrated_prototypes: support-set factor prototypes in embedding space,
    optionally ensembled with calibrated logits.

Support windows are never included in query metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.intent_hierarchy import decode_hierarchical_factors
from data.intent_primitives import decode_factors_from_primitives
from data.vocab import PROGRAM_KEYS, VOCAB
from models.hierarchical_intent_model import HierarchicalIntentModel
from models.intent_model import EMGIntentModel
from models.primitive_intent_model import PrimitiveEMGIntentModel
from models.sequence_intent_model import SequenceEMGIntentModel
from scripts.evaluate import data_cfg_with_labeler, load_checkpoint


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS": "fingers_label",
    "MOTION": "motion_label",
    "ACTIVITY": "activity_label",
}


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    vals = []
    for c in range(num_classes):
        tp = int(((pred == c) & (ref == c)).sum())
        fp = int(((pred == c) & (ref != c)).sum())
        fn = int(((pred != c) & (ref == c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        vals.append(0.0 if prec + rec == 0.0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(vals)) if vals else 0.0


def _per_factor_metrics(preds: Mapping[str, np.ndarray], refs: Mapping[str, np.ndarray]) -> Dict[str, object]:
    per = {}
    for key in PROGRAM_KEYS:
        per[key] = {
            "f1": _macro_f1(preds[key], refs[key], len(VOCAB[key])),
            "accuracy": float((preds[key] == refs[key]).mean()) if refs[key].size else 0.0,
        }
    return {
        "mean_f1": float(np.mean([per[k]["f1"] for k in PROGRAM_KEYS])),
        "per_factor": per,
    }


def _confusion_matrices(preds: Mapping[str, np.ndarray], refs: Mapping[str, np.ndarray]) -> Dict[str, List[List[int]]]:
    out: Dict[str, List[List[int]]] = {}
    for key in PROGRAM_KEYS:
        n = len(VOCAB[key])
        mat = np.zeros((n, n), dtype=np.int64)
        for r, p in zip(refs[key].astype(np.int64), preds[key].astype(np.int64)):
            if 0 <= r < n and 0 <= p < n:
                mat[r, p] += 1
        out[key] = mat.tolist()
    return out


def _collect_predictions(model, loader, device: str, max_batches: int) -> Dict[str, object]:
    state_preds: List[np.ndarray] = []
    state_targets: List[np.ndarray] = []
    logits = {k: [] for k in PROGRAM_KEYS}
    embeddings = {k: [] for k in PROGRAM_KEYS}
    refs = {k: [] for k in PROGRAM_KEYS}
    domain_group_ids: List[np.ndarray] = []
    session_group_ids: List[np.ndarray] = []
    n = 0
    model.eval()
    use_amp = device.startswith("cuda")
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.amp.autocast("cuda", enabled=False)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches > 0 and bi >= max_batches:
                break
            emg = batch.get("emg_clip", batch["emg"]).to(device, non_blocking=True)
            with amp_ctx:
                out = model(emg)
            mask = batch.get("window_mask")
            mask_np = mask.reshape(-1).cpu().numpy().astype(bool) if torch.is_tensor(mask) else None

            if "intent_state_v3" in out and "intent_state_v3" in batch:
                pred = out["intent_state_v3"].float().cpu()
                tgt = batch["intent_state_v3"].float().cpu()
                state_kind = "hierarchical"
            elif "primitive_state" in out:
                pred = out["primitive_state"].float().cpu()
                tgt = batch["primitive_targets"].float().cpu()
                state_kind = "primitive"
            else:
                raise RuntimeError(
                    "Calibrated evaluation requires `intent_state_v3` or `primitive_state` output"
                )
            if pred.dim() == 3:
                pred = pred.reshape(-1, pred.shape[-1])
                tgt = tgt.reshape(-1, tgt.shape[-1])
                if mask_np is not None:
                    pred = pred[mask_np]
                    tgt = tgt[mask_np]
            state_preds.append(pred.numpy())
            state_targets.append(tgt.numpy())

            user = batch["user_idx"].reshape(-1, 1).numpy().astype(np.int64)
            stage = batch["stage_idx"].reshape(-1, 1).numpy().astype(np.int64)
            session = batch["session_idx"].reshape(-1, 1).numpy().astype(np.int64)
            domain_gid = user * 1_000 + stage
            session_gid = session
            if pred.ndim == 2 and batch.get("window_mask") is not None:
                nwin = int(batch["window_mask"].shape[1])
                domain_gid = np.repeat(domain_gid, nwin, axis=1).reshape(-1)
                session_gid = np.repeat(session_gid, nwin, axis=1).reshape(-1)
                if mask_np is not None:
                    domain_gid = domain_gid[mask_np]
                    session_gid = session_gid[mask_np]
            else:
                domain_gid = domain_gid.reshape(-1)
                session_gid = session_gid.reshape(-1)
            domain_group_ids.append(domain_gid)
            session_group_ids.append(session_gid)

            for key in PROGRAM_KEYS:
                logit = out["logits"][key].float().cpu()
                ref = batch[FACTOR_LABEL_KEYS[key]].cpu()
                if logit.dim() == 3:
                    logit = logit.reshape(-1, logit.shape[-1])
                    ref = ref.reshape(-1)
                    if mask_np is not None:
                        logit = logit[mask_np]
                        ref = ref[mask_np]
                logits[key].append(logit.numpy())
                refs[key].append(ref.numpy())
                emb_pack = out.get("factor_embeddings") or {}
                if key in emb_pack:
                    emb = emb_pack[key].float().cpu()
                    if emb.dim() == 3:
                        emb = emb.reshape(-1, emb.shape[-1])
                        if mask_np is not None:
                            emb = emb[mask_np]
                    embeddings[key].append(emb.numpy())
            n += int(pred.shape[0])
    return {
        "state_kind": state_kind,
        "state_pred": np.concatenate(state_preds, axis=0),
        "state_target": np.concatenate(state_targets, axis=0),
        "logits": {k: np.concatenate(v, axis=0) for k, v in logits.items()},
        "embeddings": {
            k: (np.concatenate(v, axis=0) if v else np.zeros((0, 0), dtype=np.float32))
            for k, v in embeddings.items()
        },
        "refs": {k: np.concatenate(v, axis=0) for k, v in refs.items()},
        "group": np.concatenate(domain_group_ids, axis=0),
        "domain_group": np.concatenate(domain_group_ids, axis=0),
        "session_group": np.concatenate(session_group_ids, axis=0),
        "n": n,
    }


def _support_query_indices(
    domain_groups: np.ndarray,
    session_groups: np.ndarray,
    support_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    support: List[np.ndarray] = []
    query: List[np.ndarray] = []
    for gid in np.unique(domain_groups):
        idx = np.flatnonzero(domain_groups == gid)
        if idx.size < 2:
            continue
        sess = session_groups[idx]
        unique_sessions = np.unique(sess)
        if unique_sessions.size >= 2:
            rng.shuffle(unique_sessions)
            sup_parts: List[np.ndarray] = []
            qry_parts: List[np.ndarray] = []
            for sid in unique_sessions:
                sidx = idx[sess == sid]
                if sum(x.size for x in sup_parts) < support_size:
                    sup_parts.append(sidx)
                else:
                    qry_parts.append(sidx)
            if not qry_parts and len(sup_parts) > 1:
                qry_parts.append(sup_parts.pop())
            sup = np.concatenate(sup_parts) if sup_parts else np.zeros((0,), dtype=np.int64)
            qry = np.concatenate(qry_parts) if qry_parts else np.zeros((0,), dtype=np.int64)
            if sup.size > support_size:
                rng.shuffle(sup)
                overflow = sup[support_size:]
                sup = sup[:support_size]
                qry = np.concatenate([qry, overflow])
        else:
            order = idx.copy()
            rng.shuffle(order)
            n_support = min(int(support_size), max(order.size // 2, 0))
            sup = order[:n_support]
            qry = order[n_support:]
        if sup.size and qry.size:
            support.append(sup.astype(np.int64))
            query.append(qry.astype(np.int64))
    sup = np.concatenate(support) if support else np.zeros((0,), dtype=np.int64)
    qry = np.concatenate(query) if query else np.zeros((0,), dtype=np.int64)
    return sup, qry


def _fit_affine(pred: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if pred.shape[0] < 4:
        return np.ones((pred.shape[1],), dtype=np.float32), np.zeros((pred.shape[1],), dtype=np.float32)
    p_mean = pred.mean(axis=0)
    t_mean = target.mean(axis=0)
    var = pred.var(axis=0) + 1e-6
    cov = ((pred - p_mean) * (target - t_mean)).mean(axis=0)
    scale = np.clip(cov / var, 0.25, 4.0).astype(np.float32)
    bias = np.clip(t_mean - scale * p_mean, -1.0, 1.0).astype(np.float32)
    return scale, bias


def _fit_logit_calibration(logits: np.ndarray, refs: np.ndarray, num_classes: int) -> Tuple[float, np.ndarray]:
    pred = logits.argmax(axis=1)
    true_counts = np.bincount(refs, minlength=num_classes).astype(np.float64) + 1.0
    pred_counts = np.bincount(pred, minlength=num_classes).astype(np.float64) + 1.0
    prior = np.log(true_counts / true_counts.sum()) - np.log(pred_counts / pred_counts.sum())
    best_temp = 1.0
    best_f1 = -1.0
    for temp in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        cal_pred = (logits / temp + prior[None, :]).argmax(axis=1)
        f1 = _macro_f1(cal_pred, refs, num_classes)
        if f1 > best_f1:
            best_f1 = f1
            best_temp = temp
    return float(best_temp), prior.astype(np.float32)


def _logit_preds(logits: Mapping[str, np.ndarray], indices: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: logits[k][indices].argmax(axis=1).astype(np.int64) for k in PROGRAM_KEYS}


def _state_decode(kind: str, state: np.ndarray) -> Dict[str, np.ndarray]:
    if kind == "hierarchical":
        return decode_hierarchical_factors(state)
    return decode_factors_from_primitives(state)


def _calibrated_logit_preds(
    logits: Mapping[str, np.ndarray],
    refs: Mapping[str, np.ndarray],
    support: np.ndarray,
    query: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    out = {}
    meta = {}
    for key in PROGRAM_KEYS:
        temp, prior = _fit_logit_calibration(logits[key][support], refs[key][support], len(VOCAB[key]))
        out[key] = (logits[key][query] / temp + prior[None, :]).argmax(axis=1).astype(np.int64)
        meta[key] = {"temperature": temp, "prior": prior.astype(float).tolist()}
    return out, meta


def _fit_prototypes(
    emb: np.ndarray,
    refs: np.ndarray,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if emb.size == 0 or emb.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    z = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    protos = []
    classes = []
    for cls in range(num_classes):
        sel = refs == cls
        if np.any(sel):
            p = z[sel].mean(axis=0)
            p = p / max(float(np.linalg.norm(p)), 1e-8)
            protos.append(p.astype(np.float32))
            classes.append(cls)
    if not protos:
        return np.zeros((0, z.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(protos, axis=0), np.asarray(classes, dtype=np.int64)


def _prototype_logits(emb: np.ndarray, protos: np.ndarray, classes: np.ndarray, num_classes: int) -> np.ndarray:
    if emb.size == 0 or protos.size == 0:
        return np.zeros((emb.shape[0], num_classes), dtype=np.float32)
    z = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    score = z @ protos.T
    # These scores are ensembled with the network logits. Missing support
    # classes should be "no prototype evidence", not "this class is impossible";
    # otherwise small support sets can permanently suppress rare classes.
    out = np.zeros((emb.shape[0], num_classes), dtype=np.float32)
    out[:, classes] = score.astype(np.float32)
    return out


def _calibrated_prototype_preds(
    embeddings: Mapping[str, np.ndarray],
    logits: Mapping[str, np.ndarray],
    refs: Mapping[str, np.ndarray],
    support: np.ndarray,
    query: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    out = {}
    meta = {}
    weights = (0.0, 0.5, 1.0, 2.0, 4.0)
    temps = (0.5, 0.75, 1.0, 1.5, 2.0)
    for key in PROGRAM_KEYS:
        emb = embeddings.get(key)
        if emb is None or emb.size == 0 or support.size == 0:
            out[key] = logits[key][query].argmax(axis=1).astype(np.int64)
            meta[key] = {"mode": "raw_logits"}
            continue
        protos, classes = _fit_prototypes(emb[support], refs[key][support], len(VOCAB[key]))
        proto_sup = _prototype_logits(emb[support], protos, classes, len(VOCAB[key]))
        proto_q = _prototype_logits(emb[query], protos, classes, len(VOCAB[key]))
        best = (1.0, 1.0)
        best_f1 = -1.0
        for temp in temps:
            for w in weights:
                pred = (logits[key][support] / temp + w * proto_sup).argmax(axis=1)
                f1 = _macro_f1(pred.astype(np.int64), refs[key][support], len(VOCAB[key]))
                if f1 > best_f1:
                    best_f1 = f1
                    best = (float(temp), float(w))
        temp, proto_weight = best
        out[key] = (logits[key][query] / temp + proto_weight * proto_q).argmax(axis=1).astype(np.int64)
        meta[key] = {
            "mode": "prototype_logit_ensemble",
            "temperature": temp,
            "prototype_weight": proto_weight,
            "classes": classes.astype(int).tolist(),
            "support_f1": float(best_f1),
        }
    return out, meta


def _calibrated_local_prototype_preds(
    embeddings: Mapping[str, np.ndarray],
    logits: Mapping[str, np.ndarray],
    refs: Mapping[str, np.ndarray],
    groups: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    min_group_support: int = 8,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Per-domain prototypes with global fallback.

    The direct held-out metric is zero-shot. For few-shot calibration, however,
    support windows are meant to identify the new user's/stage's local EMG
    geometry. A single global support prototype averages away exactly that
    calibration signal, so this path uses same-group support prototypes when
    available and backs off to global support prototypes otherwise.
    """
    out: Dict[str, np.ndarray] = {}
    meta: Dict[str, object] = {}
    weights = (0.0, 0.5, 1.0, 2.0, 4.0)
    temps = (0.5, 0.75, 1.0, 1.5, 2.0)
    support_groups = groups[support] if support.size else np.zeros((0,), dtype=groups.dtype)
    query_groups = groups[query] if query.size else np.zeros((0,), dtype=groups.dtype)

    for key in PROGRAM_KEYS:
        num_classes = len(VOCAB[key])
        emb = embeddings.get(key)
        if emb is None or emb.size == 0 or support.size == 0:
            out[key] = logits[key][query].argmax(axis=1).astype(np.int64)
            meta[key] = {"mode": "raw_logits"}
            continue

        global_protos, global_classes = _fit_prototypes(emb[support], refs[key][support], num_classes)
        proto_sup = np.zeros((support.size, num_classes), dtype=np.float32)
        for gid in np.unique(support_groups):
            local_pos = np.flatnonzero(support_groups == gid)
            local_idx = support[local_pos]
            if local_idx.size >= min_group_support:
                protos, classes = _fit_prototypes(emb[local_idx], refs[key][local_idx], num_classes)
            else:
                protos, classes = global_protos, global_classes
            proto_sup[local_pos] = _prototype_logits(emb[local_idx], protos, classes, num_classes)

        best = (1.0, 1.0)
        best_f1 = -1.0
        for temp in temps:
            for w in weights:
                pred = (logits[key][support] / temp + w * proto_sup).argmax(axis=1)
                f1 = _macro_f1(pred.astype(np.int64), refs[key][support], num_classes)
                if f1 > best_f1:
                    best_f1 = f1
                    best = (float(temp), float(w))

        temp, proto_weight = best
        preds = np.zeros((query.size,), dtype=np.int64)
        local_groups_used = 0
        for gid in np.unique(query_groups):
            qpos = np.flatnonzero(query_groups == gid)
            qidx = query[qpos]
            local_idx = support[support_groups == gid]
            if local_idx.size >= min_group_support:
                protos, classes = _fit_prototypes(emb[local_idx], refs[key][local_idx], num_classes)
                local_groups_used += 1
            else:
                protos, classes = global_protos, global_classes
            proto_q = _prototype_logits(emb[qidx], protos, classes, num_classes)
            preds[qpos] = (logits[key][qidx] / temp + proto_weight * proto_q).argmax(axis=1).astype(np.int64)

        out[key] = preds
        meta[key] = {
            "mode": "local_group_prototype_logit_ensemble",
            "temperature": temp,
            "prototype_weight": proto_weight,
            "support_f1": float(best_f1),
            "local_groups_used": int(local_groups_used),
            "min_group_support": int(min_group_support),
        }
    return out, meta


def _calibrated_adapted_embedding_preds(
    embeddings: Mapping[str, np.ndarray],
    logits: Mapping[str, np.ndarray],
    refs: Mapping[str, np.ndarray],
    groups: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    min_group_support: int = 8,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Feature scale/bias adaptation before prototype classification.

    This is a deterministic lightweight stand-in for FiLM-style support
    adaptation: within each held-out user/stage group, support embeddings are
    standardized to the global support embedding geometry; query embeddings in
    the same group receive the same affine transform.
    """
    out: Dict[str, np.ndarray] = {}
    meta: Dict[str, object] = {}
    weights = (0.5, 1.0, 2.0, 4.0)
    temps = (0.75, 1.0, 1.5)
    support_groups = groups[support] if support.size else np.zeros((0,), dtype=groups.dtype)
    query_groups = groups[query] if query.size else np.zeros((0,), dtype=groups.dtype)

    for key in PROGRAM_KEYS:
        num_classes = len(VOCAB[key])
        emb = embeddings.get(key)
        if emb is None or emb.size == 0 or support.size == 0:
            out[key] = logits[key][query].argmax(axis=1).astype(np.int64)
            meta[key] = {"mode": "raw_logits"}
            continue

        global_mean = emb[support].mean(axis=0, keepdims=True)
        global_std = emb[support].std(axis=0, keepdims=True) + 1e-4

        adapted_support = emb[support].copy()
        group_stats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for gid in np.unique(support_groups):
            local_pos = np.flatnonzero(support_groups == gid)
            local_idx = support[local_pos]
            if local_idx.size >= min_group_support:
                local_mean = emb[local_idx].mean(axis=0, keepdims=True)
                local_std = emb[local_idx].std(axis=0, keepdims=True) + 1e-4
                group_stats[int(gid)] = (local_mean, local_std)
                adapted_support[local_pos] = (emb[local_idx] - local_mean) / local_std * global_std + global_mean

        protos, classes = _fit_prototypes(adapted_support, refs[key][support], num_classes)
        proto_sup = _prototype_logits(adapted_support, protos, classes, num_classes)
        best = (1.0, 1.0)
        best_f1 = -1.0
        for temp in temps:
            for w in weights:
                pred = (logits[key][support] / temp + w * proto_sup).argmax(axis=1)
                f1 = _macro_f1(pred.astype(np.int64), refs[key][support], num_classes)
                if f1 > best_f1:
                    best_f1 = f1
                    best = (float(temp), float(w))

        temp, proto_weight = best
        preds = np.zeros((query.size,), dtype=np.int64)
        adapted_groups_used = 0
        for gid in np.unique(query_groups):
            qpos = np.flatnonzero(query_groups == gid)
            qidx = query[qpos]
            if int(gid) in group_stats:
                local_mean, local_std = group_stats[int(gid)]
                q_emb = (emb[qidx] - local_mean) / local_std * global_std + global_mean
                adapted_groups_used += 1
            else:
                q_emb = emb[qidx]
            proto_q = _prototype_logits(q_emb, protos, classes, num_classes)
            preds[qpos] = (logits[key][qidx] / temp + proto_weight * proto_q).argmax(axis=1).astype(np.int64)

        out[key] = preds
        meta[key] = {
            "mode": "feature_affine_adapted_prototype_logit_ensemble",
            "temperature": temp,
            "prototype_weight": proto_weight,
            "support_f1": float(best_f1),
            "adapted_groups_used": int(adapted_groups_used),
            "min_group_support": int(min_group_support),
        }
    return out, meta


def main():
    ap = argparse.ArgumentParser(description="Few-shot calibrated EMG intent evaluation")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/intent_v7/best_f1.pt")
    ap.add_argument("--out", default="checkpoints/intent_v7/calibrated_eval.json")
    ap.add_argument("--support-sizes", nargs="+", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = data_cfg_with_labeler(cfg)
    train_cfg = cfg["training"]
    eval_cfg = cfg["eval"]
    if args.support_sizes is None:
        args.support_sizes = list(eval_cfg.get("support_sizes", [0, 16, 32, 64, 128, 256, 512, 1024]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_type = str(cfg.get("model", {}).get("type", "")).lower()
    sequence_training = bool(data_cfg.get("sequence_training", False)) or float(data_cfg.get("clip_sec", data_cfg.get("window_sec", 1.0))) > float(data_cfg.get("window_sec", 1.0)) + 1e-6
    if model_type in {"hierarchical", "hier_intent", "hier_intent_v1", "calibrated_context", "calibrated_context_v1"}:
        model = HierarchicalIntentModel(cfg).to(device)
    elif model_type == "primitive":
        model = PrimitiveEMGIntentModel(cfg).to(device)
    elif model_type == "sequence" or sequence_training:
        model = SequenceEMGIntentModel(cfg).to(device)
    else:
        model = EMGIntentModel(cfg).to(device)
    load_checkpoint(model, args.checkpoint, device, use_ema=True)

    batch_size = args.batch_size or int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 0))
    all_results: Dict[str, object] = {
        "checkpoint": args.checkpoint,
        "support_sizes": args.support_sizes,
        "splits": {},
    }

    for split in eval_cfg["splits"]:
        print(f"\n[calibration] loading {split}")
        loader, _ = get_dataloader(data_cfg, split=split, batch_size=batch_size, num_workers=num_workers)
        pack = _collect_predictions(model, loader, device=device, max_batches=args.max_batches)
        refs = pack["refs"]
        logits = pack["logits"]
        state_kind = str(pack["state_kind"])
        state = pack["state_pred"]
        target = pack["state_target"]
        embeddings = pack["embeddings"]
        groups = pack["domain_group"]
        sessions = pack["session_group"]
        split_result = {"n": int(pack["n"]), "support": {}}

        raw_state = _state_decode(state_kind, state)
        zero_direct = _per_factor_metrics(_logit_preds(logits, np.arange(state.shape[0])), refs)
        zero_state = _per_factor_metrics(raw_state, refs)
        split_result["zero_shot_direct"] = zero_direct
        split_result["zero_shot_state"] = zero_state
        split_result["zero_shot_confusion"] = _confusion_matrices(
            _logit_preds(logits, np.arange(state.shape[0])), refs
        )
        # Backward-compatible key for older notebooks.
        split_result["zero_shot_primitive"] = zero_state

        for support_size in args.support_sizes:
            support, query = _support_query_indices(groups, sessions, int(support_size), args.seed)
            if support_size == 0:
                support = np.zeros((0,), dtype=np.int64)
                query = np.arange(state.shape[0], dtype=np.int64)
            if query.size == 0:
                continue
            scale, bias = _fit_affine(state[support], target[support]) if support.size else (
                np.ones((state.shape[1],), dtype=np.float32),
                np.zeros((state.shape[1],), dtype=np.float32),
            )
            state_cal = state[query] * scale[None, :] + bias[None, :]
            pred_state_cal = _state_decode(state_kind, state_cal)
            query_refs = {k: refs[k][query] for k in PROGRAM_KEYS}
            state_metrics = _per_factor_metrics(pred_state_cal, query_refs)

            if support.size:
                pred_logit_cal, logit_meta = _calibrated_logit_preds(logits, refs, support, query)
                pred_proto_cal, proto_meta = _calibrated_prototype_preds(embeddings, logits, refs, support, query)
                pred_local_proto_cal, local_proto_meta = _calibrated_local_prototype_preds(
                    embeddings, logits, refs, groups, support, query
                )
                pred_adapted_cal, adapted_meta = _calibrated_adapted_embedding_preds(
                    embeddings, logits, refs, groups, support, query
                )
            else:
                pred_logit_cal, logit_meta = _logit_preds(logits, query), {}
                pred_proto_cal, proto_meta = pred_logit_cal, {}
                pred_local_proto_cal, local_proto_meta = pred_logit_cal, {}
                pred_adapted_cal, adapted_meta = pred_logit_cal, {}
            logit_metrics = _per_factor_metrics(pred_logit_cal, query_refs)
            proto_metrics = _per_factor_metrics(pred_proto_cal, query_refs)
            local_proto_metrics = _per_factor_metrics(pred_local_proto_cal, query_refs)
            adapted_metrics = _per_factor_metrics(pred_adapted_cal, query_refs)
            split_result["support"][str(support_size)] = {
                "support_n": int(support.size),
                "query_n": int(query.size),
                "calibrated_state": state_metrics,
                "calibrated_primitive": state_metrics,
                "calibrated_logits": logit_metrics,
                "calibrated_prototypes": proto_metrics,
                "calibrated_local_prototypes": local_proto_metrics,
                "calibrated_adapted_embeddings": adapted_metrics,
                "primitive_scale": scale.astype(float).tolist(),
                "primitive_bias": bias.astype(float).tolist(),
                "logit_calibration": logit_meta,
                "prototype_calibration": proto_meta,
                "local_prototype_calibration": local_proto_meta,
                "adapted_embedding_calibration": adapted_meta,
                "confusion": {
                    "logits": _confusion_matrices(pred_logit_cal, query_refs),
                    "local_prototypes": _confusion_matrices(pred_local_proto_cal, query_refs),
                    "adapted_embeddings": _confusion_matrices(pred_adapted_cal, query_refs),
                },
            }
            print(
                f"  {split} support={support_size:<4d} "
                f"stateF1={state_metrics['mean_f1']:.3f} "
                f"logitF1={logit_metrics['mean_f1']:.3f} "
                f"protoF1={proto_metrics['mean_f1']:.3f} "
                f"localProtoF1={local_proto_metrics['mean_f1']:.3f} "
                f"adaptF1={adapted_metrics['mean_f1']:.3f} "
                f"query={query.size}"
            )
        all_results["splits"][split] = split_result

    # Aggregate by support size.
    aggregate = {}
    for s in args.support_sizes:
        vals_p = []
        vals_l = []
        vals_proto = []
        vals_local_proto = []
        vals_adapted = []
        for split_result in all_results["splits"].values():  # type: ignore[union-attr]
            item = split_result["support"].get(str(s))  # type: ignore[index]
            if item:
                vals_p.append(item["calibrated_state"]["mean_f1"])
                vals_l.append(item["calibrated_logits"]["mean_f1"])
                vals_proto.append(item["calibrated_prototypes"]["mean_f1"])
                vals_local_proto.append(item["calibrated_local_prototypes"]["mean_f1"])
                vals_adapted.append(item["calibrated_adapted_embeddings"]["mean_f1"])
        aggregate[str(s)] = {
            "avg_calibrated_state_f1": float(np.mean(vals_p)) if vals_p else 0.0,
            "avg_calibrated_primitive_f1": float(np.mean(vals_p)) if vals_p else 0.0,
            "avg_calibrated_logit_f1": float(np.mean(vals_l)) if vals_l else 0.0,
            "avg_calibrated_prototype_f1": float(np.mean(vals_proto)) if vals_proto else 0.0,
            "avg_calibrated_local_prototype_f1": float(np.mean(vals_local_proto)) if vals_local_proto else 0.0,
            "avg_calibrated_adapted_embedding_f1": float(np.mean(vals_adapted)) if vals_adapted else 0.0,
        }
    all_results["aggregate"] = aggregate
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote calibrated evaluation: {args.out}")


if __name__ == "__main__":
    main()
