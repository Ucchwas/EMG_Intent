"""Few-shot support adapters for session-level program intent.

The v4 protocol evaluates exact stage ID with labeled support sessions from the
target domain.  These utilities keep that adaptation deterministic and shared
between training diagnostics and final evaluation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np


def _safe_normalize(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(denom, 1e-8)


def _support_standardize(emb: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Embedding scale/bias adapter fitted only on support samples."""
    z = np.asarray(emb, dtype=np.float32)
    if support.size == 0:
        return _safe_normalize(z)
    mu = z[support].mean(axis=0, keepdims=True)
    sigma = z[support].std(axis=0, keepdims=True)
    z = (z - mu) / np.maximum(sigma, 0.05)
    return _safe_normalize(z)


def _support_standardize_blocks(
    emb: np.ndarray,
    support: np.ndarray,
    feature_blocks: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Apply support scale/bias separately to embedding and token blocks."""
    z = np.asarray(emb, dtype=np.float32)
    if not feature_blocks:
        return _support_standardize(z, support)
    dims = [int(x) for x in feature_blocks if int(x) > 0]
    if sum(dims) != z.shape[1]:
        return _support_standardize(z, support)
    parts = []
    start = 0
    for dim in dims:
        parts.append(_support_standardize(z[:, start:start + dim], support))
        start += dim
    return _safe_normalize(np.concatenate(parts, axis=1))


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    vals = []
    for cls in range(int(num_classes)):
        tp = int(((pred == cls) & (ref == cls)).sum())
        fp = int(((pred == cls) & (ref != cls)).sum())
        fn = int(((pred != cls) & (ref == cls)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        vals.append(0.0 if prec + rec == 0.0 else 2.0 * prec * rec / (prec + rec))
    return float(np.mean(vals)) if vals else 0.0


def _accuracy(pred: np.ndarray, ref: np.ndarray) -> float:
    return float((pred == ref).mean()) if ref.size else 0.0


def _zscore_rows(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    return (logits - logits.mean(axis=1, keepdims=True)) / np.maximum(logits.std(axis=1, keepdims=True), 1e-6)


def _fit_prototypes(z: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> np.ndarray:
    protos = []
    for cls in classes.astype(np.int64).tolist():
        sel = labels == int(cls)
        p = z[sel].mean(axis=0)
        protos.append(p / max(float(np.linalg.norm(p)), 1e-8))
    return np.stack(protos, axis=0).astype(np.float32)


def _ridge_logits(
    z_support: np.ndarray,
    y_support: np.ndarray,
    z_eval: np.ndarray,
    classes: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    class_to_local = {int(cls): i for i, cls in enumerate(classes.astype(np.int64).tolist())}
    y = np.zeros((y_support.shape[0], classes.shape[0]), dtype=np.float32)
    for row, cls in enumerate(y_support.astype(np.int64).tolist()):
        if int(cls) in class_to_local:
            y[row, class_to_local[int(cls)]] = 1.0
    xs = np.concatenate([z_support.astype(np.float32), np.ones((z_support.shape[0], 1), dtype=np.float32)], axis=1)
    xq = np.concatenate([z_eval.astype(np.float32), np.ones((z_eval.shape[0], 1), dtype=np.float32)], axis=1)
    eye = np.eye(xs.shape[1], dtype=np.float32) * float(alpha)
    eye[-1, -1] = 0.0
    try:
        w = np.linalg.solve(xs.T @ xs + eye, xs.T @ y)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(xs.T @ xs + eye) @ xs.T @ y
    return (xq @ w).astype(np.float32)


def _logistic_logits(
    z_support: np.ndarray,
    y_support: np.ndarray,
    z_eval: np.ndarray,
    classes: np.ndarray,
    l2: float = 0.01,
    lr: float = 0.25,
    steps: int = 160,
) -> np.ndarray:
    """Small deterministic multinomial logistic head fitted on support only."""
    class_to_local = {int(cls): i for i, cls in enumerate(classes.astype(np.int64).tolist())}
    xs = np.concatenate([z_support.astype(np.float32), np.ones((z_support.shape[0], 1), dtype=np.float32)], axis=1)
    xq = np.concatenate([z_eval.astype(np.float32), np.ones((z_eval.shape[0], 1), dtype=np.float32)], axis=1)
    y = np.zeros((xs.shape[0], classes.shape[0]), dtype=np.float32)
    for row, cls in enumerate(y_support.astype(np.int64).tolist()):
        if int(cls) in class_to_local:
            y[row, class_to_local[int(cls)]] = 1.0
    w = np.zeros((xs.shape[1], classes.shape[0]), dtype=np.float32)
    n = max(float(xs.shape[0]), 1.0)
    step = float(lr)
    reg = float(l2)
    for _ in range(max(int(steps), 1)):
        logits = xs @ w
        probs = _softmax(logits, axis=1)
        grad = xs.T @ (probs - y) / n
        grad[:-1] += reg * w[:-1]
        w -= step * grad.astype(np.float32)
        if not np.isfinite(w).all():
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            step *= 0.5
    return (xq @ w).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(x)
    return exp / np.maximum(exp.sum(axis=axis, keepdims=True), 1e-8)


def _refine_prototypes(
    z: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    labels: np.ndarray,
    classes: np.ndarray,
    init_logits: np.ndarray,
    steps: int = 3,
    query_weight: float = 0.25,
    temperature: float = 0.12,
) -> np.ndarray:
    proto = _fit_prototypes(z[support], labels[support], classes)
    if query.size == 0 or steps <= 0:
        return proto
    probs = _softmax(init_logits / max(float(temperature), 1e-4), axis=1)
    zq = z[query]
    for _ in range(int(steps)):
        updated = []
        proto_logits = zq @ proto.T / max(float(temperature), 1e-4)
        probs = 0.5 * probs + 0.5 * _softmax(proto_logits, axis=1)
        for j, cls in enumerate(classes.astype(np.int64).tolist()):
            hard = z[support[labels[support] == int(cls)]]
            soft_w = probs[:, j:j + 1] * float(query_weight)
            denom = max(float(hard.shape[0]) + float(soft_w.sum()), 1e-8)
            p = (hard.sum(axis=0) + (soft_w * zq).sum(axis=0)) / denom
            updated.append(p / max(float(np.linalg.norm(p)), 1e-8))
        proto = np.stack(updated, axis=0).astype(np.float32)
    return proto


def calibrated_stage_predictions(
    emb: np.ndarray,
    labels: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    *,
    stage_logits: Optional[np.ndarray] = None,
    semantic_prototypes: Optional[np.ndarray] = None,
    num_classes: int,
    temperature: float = 0.12,
    ridge_alpha: float = 1.0,
    raw_weight: float = 0.15,
    prototype_weight: float = 0.45,
    ridge_weight: float = 0.25,
    semantic_weight: float = 0.15,
    logistic_l2: float = 0.01,
    logistic_lr: float = 0.25,
    logistic_steps: int = 160,
    ridge_proto_weight: float = 0.5,
    transductive_steps: int = 3,
    transductive_query_weight: float = 0.25,
    feature_blocks: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Fit v4 support adapters and predict query labels.

    Returns per-mode predictions plus the primary inductive ensemble.  All
    learned quantities are fitted on support labels only; transductive mode may
    additionally use unlabeled query embeddings for prototype refinement.
    """
    labels = np.asarray(labels, dtype=np.int64)
    support = np.asarray(support, dtype=np.int64)
    query = np.asarray(query, dtype=np.int64)
    if query.size == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return {
            "classes": [],
            "query": query,
            "ref": empty,
            "adapter_inductive": empty,
            "adapter_transductive": empty,
            "prototype": empty,
            "ridge": empty,
            "logistic": empty,
            "ridge_proto_ensemble": empty,
            "raw_logit": empty,
        }
    if support.size == 0:
        raw_pred = (
            np.asarray(stage_logits, dtype=np.float32)[query].argmax(axis=1).astype(np.int64)
            if stage_logits is not None
            else np.zeros((query.size,), dtype=np.int64)
        )
        return {
            "classes": [],
            "query": query,
            "ref": labels[query],
            "adapter_inductive": raw_pred,
            "adapter_transductive": raw_pred,
            "prototype": raw_pred,
            "ridge": raw_pred,
            "logistic": raw_pred,
            "ridge_proto_ensemble": raw_pred,
            "raw_logit": raw_pred,
        }
    classes = np.asarray(sorted(int(c) for c in np.unique(labels[support])), dtype=np.int64)
    if classes.size < 2:
        raw_pred = np.full((query.size,), int(classes[0]) if classes.size else 0, dtype=np.int64)
        return {
            "classes": classes.tolist(),
            "query": query,
            "ref": labels[query],
            "adapter_inductive": raw_pred,
            "adapter_transductive": raw_pred,
            "prototype": raw_pred,
            "ridge": raw_pred,
            "logistic": raw_pred,
            "ridge_proto_ensemble": raw_pred,
            "raw_logit": raw_pred,
        }

    z = _support_standardize_blocks(emb, support, feature_blocks)
    proto = _fit_prototypes(z[support], labels[support], classes)
    proto_logits = z[query] @ proto.T / max(float(temperature), 1e-4)
    ridge_logits = _ridge_logits(z[support], labels[support], z[query], classes, alpha=ridge_alpha)
    logistic_logits = _logistic_logits(
        z[support],
        labels[support],
        z[query],
        classes,
        l2=logistic_l2,
        lr=logistic_lr,
        steps=logistic_steps,
    )
    rp_weight = float(np.clip(ridge_proto_weight, 0.0, 1.0))
    ridge_proto_logits = (
        rp_weight * _zscore_rows(ridge_logits)
        + (1.0 - rp_weight) * _zscore_rows(proto_logits)
    )
    logits_parts = [
        float(prototype_weight) * _zscore_rows(proto_logits),
        float(ridge_weight) * _zscore_rows(ridge_logits),
    ]
    raw_pred = classes[proto_logits.argmax(axis=1)]
    raw_logits_local = None
    if stage_logits is not None:
        raw_logits_local = np.asarray(stage_logits, dtype=np.float32)[query][:, classes]
        logits_parts.append(float(raw_weight) * _zscore_rows(raw_logits_local))
        raw_pred = classes[raw_logits_local.argmax(axis=1)]
    sem_logits = None
    if semantic_prototypes is not None:
        sem = _safe_normalize(np.asarray(semantic_prototypes, dtype=np.float32), axis=1)
        sem_logits = z[query] @ sem[classes].T / max(float(temperature), 1e-4)
        logits_parts.append(float(semantic_weight) * _zscore_rows(sem_logits))
    ensemble_logits = np.sum(np.stack(logits_parts, axis=0), axis=0)
    trans_proto = _refine_prototypes(
        z, support, query, labels, classes, ensemble_logits,
        steps=transductive_steps,
        query_weight=transductive_query_weight,
        temperature=temperature,
    )
    trans_logits = z[query] @ trans_proto.T / max(float(temperature), 1e-4)
    trans_parts = [
        float(prototype_weight) * _zscore_rows(trans_logits),
        float(ridge_weight) * _zscore_rows(ridge_logits),
    ]
    if raw_logits_local is not None:
        trans_parts.append(float(raw_weight) * _zscore_rows(raw_logits_local))
    if sem_logits is not None:
        trans_parts.append(float(semantic_weight) * _zscore_rows(sem_logits))
    trans_ensemble = np.sum(np.stack(trans_parts, axis=0), axis=0)
    return {
        "classes": classes.tolist(),
        "query": query,
        "ref": labels[query],
        "adapter_inductive": classes[ensemble_logits.argmax(axis=1)],
        "adapter_transductive": classes[trans_ensemble.argmax(axis=1)],
        "prototype": classes[proto_logits.argmax(axis=1)],
        "ridge": classes[ridge_logits.argmax(axis=1)],
        "logistic": classes[logistic_logits.argmax(axis=1)],
        "ridge_proto_ensemble": classes[ridge_proto_logits.argmax(axis=1)],
        "raw_logit": raw_pred,
    }


def calibrated_stage_metrics(
    emb: np.ndarray,
    labels: np.ndarray,
    support: np.ndarray,
    query: np.ndarray,
    *,
    stage_logits: Optional[np.ndarray] = None,
    semantic_prototypes: Optional[np.ndarray] = None,
    num_classes: int,
    **kwargs: Any,
) -> Dict[str, Any]:
    pred = calibrated_stage_predictions(
        emb,
        labels,
        support,
        query,
        stage_logits=stage_logits,
        semantic_prototypes=semantic_prototypes,
        num_classes=num_classes,
        **kwargs,
    )
    ref = np.asarray(pred["ref"], dtype=np.int64)
    out: Dict[str, Any] = {
        "support_n": int(np.asarray(support).size),
        "query_n": int(np.asarray(query).size),
        "support_classes": [int(c) for c in pred.get("classes", [])],
    }
    for name in (
        "adapter_inductive",
        "adapter_transductive",
        "prototype",
        "ridge",
        "logistic",
        "ridge_proto_ensemble",
        "raw_logit",
    ):
        p = np.asarray(pred[name], dtype=np.int64)
        f1 = _macro_f1(p, ref, num_classes)
        acc = _accuracy(p, ref)
        out[f"{name}_stage_macro_f1"] = f1
        out[f"{name}_stage_accuracy"] = acc
    if int(np.asarray(support).size) > 0:
        out["stage_macro_f1"] = out["ridge_stage_macro_f1"]
        out["stage_accuracy"] = out["ridge_stage_accuracy"]
        out["official_mode"] = "ridge"
    else:
        out["stage_macro_f1"] = out["raw_logit_stage_macro_f1"]
        out["stage_accuracy"] = out["raw_logit_stage_accuracy"]
        out["official_mode"] = "raw_logit"
    out["transductive_stage_macro_f1"] = out["adapter_transductive_stage_macro_f1"]
    out["transductive_stage_accuracy"] = out["adapter_transductive_stage_accuracy"]
    return out


__all__ = [
    "calibrated_stage_metrics",
    "calibrated_stage_predictions",
]
