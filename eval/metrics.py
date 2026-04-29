"""Evaluation metrics for program prediction."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from data.label_generator import parse_program
from data.vocab import PROGRAM_KEYS, VOCAB



def exact_match(preds: List[str], refs: List[str]) -> float:
    assert len(preds) == len(refs)
    return float(np.mean([p.strip() == r.strip() for p, r in zip(preds, refs)])) if refs else 0.0



def semantic_validity(preds: List[str]) -> float:
    return float(np.mean([parse_program(p) is not None for p in preds])) if preds else 0.0



def per_factor_accuracy(preds: List[str], refs: List[str]) -> Dict[str, float]:
    counts = {k: {"correct": 0, "total": 0} for k in PROGRAM_KEYS}
    for pred, ref in zip(preds, refs):
        ref_d = parse_program(ref)
        pred_d = parse_program(pred)
        if ref_d is None:
            continue
        for key in PROGRAM_KEYS:
            counts[key]["total"] += 1
            if pred_d is not None and pred_d.get(key) == ref_d.get(key):
                counts[key]["correct"] += 1
    return {k: (v["correct"] / v["total"] if v["total"] else 0.0) for k, v in counts.items()}



def per_factor_f1(preds: List[str], refs: List[str]) -> Dict[str, float]:
    result = {}
    for key in PROGRAM_KEYS:
        classes = VOCAB[key]
        y_true, y_pred = [], []
        for pred, ref in zip(preds, refs):
            ref_d = parse_program(ref)
            pred_d = parse_program(pred)
            if ref_d is None:
                continue
            y_true.append(ref_d[key])
            y_pred.append(pred_d[key] if pred_d is not None else classes[0])
        result[key] = float(f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)) if y_true else 0.0
    return result



def per_factor_class_f1(preds: List[str], refs: List[str]) -> Dict[str, Dict[str, float]]:
    result = {}
    for key in PROGRAM_KEYS:
        classes = VOCAB[key]
        y_true, y_pred = [], []
        for pred, ref in zip(preds, refs):
            ref_d = parse_program(ref)
            pred_d = parse_program(pred)
            if ref_d is None:
                continue
            y_true.append(ref_d[key])
            y_pred.append(pred_d[key] if pred_d is not None else classes[0])
        if not y_true:
            result[key] = {cls: 0.0 for cls in classes}
            continue
        scores = f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
        result[key] = {cls: float(score) for cls, score in zip(classes, scores.tolist())}
    return result



def per_factor_confusion(preds: List[str], refs: List[str]) -> Dict[str, Dict[str, List[int]]]:
    result = {}
    for key in PROGRAM_KEYS:
        classes = VOCAB[key]
        y_true, y_pred = [], []
        for pred, ref in zip(preds, refs):
            ref_d = parse_program(ref)
            pred_d = parse_program(pred)
            if ref_d is None:
                continue
            y_true.append(ref_d[key])
            y_pred.append(pred_d[key] if pred_d is not None else classes[0])
        if not y_true:
            result[key] = {cls: [0 for _ in classes] for cls in classes}
            continue
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        result[key] = {cls: [int(x) for x in row] for cls, row in zip(classes, cm.tolist())}
    return result



def per_factor_classification_report(preds: List[str], refs: List[str]) -> Dict[str, str]:
    reports = {}
    for key in PROGRAM_KEYS:
        classes = VOCAB[key]
        y_true, y_pred = [], []
        for pred, ref in zip(preds, refs):
            ref_d = parse_program(ref)
            pred_d = parse_program(pred)
            if ref_d is None:
                continue
            y_true.append(ref_d[key])
            y_pred.append(pred_d[key] if pred_d is not None else classes[0])
        if y_true:
            reports[key] = classification_report(y_true, y_pred, labels=classes, zero_division=0, target_names=classes)
    return reports



def evaluate(preds: List[str], refs: List[str], split_name: str = "", verbose: bool = True) -> Dict[str, float]:
    results: Dict[str, float] = {}
    results["exact_match"] = exact_match(preds, refs)
    results["semantic_validity"] = semantic_validity(preds)
    acc = per_factor_accuracy(preds, refs)
    f1 = per_factor_f1(preds, refs)
    for key in PROGRAM_KEYS:
        results[f"{key}_acc"] = acc[key]
        results[f"{key}_f1"] = f1[key]
    results["mean_factor_acc"] = float(np.mean(list(acc.values()))) if acc else 0.0
    results["mean_factor_f1"] = float(np.mean(list(f1.values()))) if f1 else 0.0
    if verbose:
        label = f" [{split_name}]" if split_name else ""
        print(f"\n── Evaluation{label} {'─' * max(2, 40 - len(label))}")
        print(f"  Samples           : {len(refs)}")
        print(f"  Exact match       : {results['exact_match']:.3f}")
        print(f"  Semantic validity : {results['semantic_validity']:.3f}")
        print(f"  Mean factor acc   : {results['mean_factor_acc']:.3f}")
        print(f"  Mean factor F1    : {results['mean_factor_f1']:.3f}")
        for key in PROGRAM_KEYS:
            print(f"  {key:10s}  acc={acc[key]:.3f}  f1={f1[key]:.3f}")
    return results



def confidence_bucket_summary(preds: List[str], refs: List[str], confidence_rows: List[dict], bins: List[float] | None = None) -> Dict[str, Dict[str, float]]:
    bins = bins or [0.0, 0.4, 0.6, 0.8, 1.01]
    bucket_hits = {(bins[i], bins[i + 1]): [] for i in range(len(bins) - 1)}
    for pred, ref, conf in zip(preds, refs, confidence_rows):
        ref_d = parse_program(ref)
        pred_d = parse_program(pred)
        if ref_d is None:
            continue
        avg_conf = float(np.mean(list(conf.values()))) if conf else 0.0
        correct = float(all(pred_d is not None and pred_d.get(k) == ref_d.get(k) for k in PROGRAM_KEYS))
        for lo, hi in bucket_hits:
            if lo <= avg_conf < hi:
                bucket_hits[(lo, hi)].append(correct)
                break
    return {
        f"{lo:.1f}-{hi:.1f}": {
            "count": len(vals),
            "exact_match": float(np.mean(vals)) if vals else 0.0,
        }
        for (lo, hi), vals in bucket_hits.items()
    }



def print_comparison(llm_m: Dict[str, float], base_m: Dict[str, float], split_name: str = ""):
    label = f" [{split_name}]" if split_name else ""
    print(f"\n── LLM vs Baseline{label} {'─' * max(2, 36 - len(label))}")
    metrics = ["exact_match", "semantic_validity", "mean_factor_acc", "mean_factor_f1"] + [f"{k}_f1" for k in PROGRAM_KEYS]
    print(f"  {'Metric':24s}  {'LLM':>8s}  {'Baseline':>8s}  {'Delta':>8s}")
    print("  " + "─" * 56)
    for metric in metrics:
        l = llm_m.get(metric, 0.0)
        b = base_m.get(metric, 0.0)
        print(f"  {metric:24s}  {l:8.3f}  {b:8.3f}  {l - b:+8.3f}")
