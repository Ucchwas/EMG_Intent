"""Paper-ready calibration and learnability report for program_intent_v5.

This script does not train.  It loads existing checkpoints, extracts
session-level feature blocks, runs support-set classifiers, and writes the
diagnostics needed to decide whether more training is justified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.program_intent import (
    PROGRAM_ACTION_TOKEN_COUNT,
    PROGRAM_FAMILIES,
    PROGRAM_TAGS,
    STAGE_NAMES,
    audit_program_metadata,
)
from models.program_intent_model import ProgramIntentModel
from scripts.evaluate_program_intent import _collect, _metrics, _teacher_pack
from train.program_calibration import calibrated_stage_metrics, calibrated_stage_predictions
from train.program_trainer import (
    _aggregate_sessions,
    _fewshot_feature_views,
    _semantic_feature_matrix,
    _support_query_by_stage_sessions_per_class,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _safe_mean(vals: Iterable[float]) -> float:
    arr = np.asarray([float(v) for v in vals], dtype=np.float64)
    return float(arr.mean()) if arr.size else 0.0


def _confusion(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> np.ndarray:
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, r in zip(pred.astype(np.int64), ref.astype(np.int64)):
        if 0 <= int(r) < num_classes and 0 <= int(p) < num_classes:
            mat[int(r), int(p)] += 1
    return mat


def _per_stage_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for cls in range(num_classes):
        tp = int(((pred == cls) & (ref == cls)).sum())
        fp = int(((pred == cls) & (ref != cls)).sum())
        fn = int(((pred != cls) & (ref == cls)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        out[STAGE_NAMES[cls]] = 0.0 if prec + rec == 0.0 else float(2.0 * prec * rec / (prec + rec))
    return out


def _adapter_cfg(train_cfg: Mapping[str, Any], overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    cfg = {
        "temperature": float(train_cfg.get("program_adapter_temperature", train_cfg.get("prototype_temperature", 0.12))),
        "ridge_alpha": float(train_cfg.get("program_adapter_ridge_alpha", 1.0)),
        "raw_weight": float(train_cfg.get("program_adapter_raw_weight", 0.10)),
        "prototype_weight": float(train_cfg.get("program_adapter_prototype_weight", 0.45)),
        "ridge_weight": float(train_cfg.get("program_adapter_ridge_weight", 0.25)),
        "semantic_weight": float(train_cfg.get("program_adapter_semantic_weight", 0.20)),
        "transductive_steps": int(train_cfg.get("program_adapter_transductive_steps", 3)),
        "transductive_query_weight": float(train_cfg.get("program_adapter_transductive_query_weight", 0.25)),
        "logistic_l2": float(train_cfg.get("program_adapter_logistic_l2", 0.01)),
        "logistic_lr": float(train_cfg.get("program_adapter_logistic_lr", 0.25)),
        "logistic_steps": int(train_cfg.get("program_adapter_logistic_steps", 160)),
        "ridge_proto_weight": float(train_cfg.get("program_adapter_ridge_proto_weight", 0.50)),
    }
    if overrides:
        cfg.update(dict(overrides))
    return cfg


def _feature_views(sess: Mapping[str, Any], train_cfg: Mapping[str, Any]) -> Dict[str, Tuple[np.ndarray, Optional[Sequence[int]]]]:
    semantic_feat = _semantic_feature_matrix(sess)
    hist = (
        np.asarray(sess["action_token_hist"], dtype=np.float32)
        if "action_token_hist" in sess and np.asarray(sess["action_token_hist"]).ndim == 2
        else None
    )
    return _fewshot_feature_views(
        np.asarray(sess["stage_emb"], dtype=np.float32),
        hist,
        float(train_cfg.get("program_action_hist_fewshot_weight", 1.0)),
        semantic_feat=semantic_feat,
        semantic_weight=float(train_cfg.get("program_semantic_fewshot_weight", 0.0)),
        clip_stage_emb_mean=np.asarray(sess.get("clip_stage_emb_mean"), dtype=np.float32)
        if "clip_stage_emb_mean" in sess else None,
        clip_stage_emb_std=np.asarray(sess.get("clip_stage_emb_std"), dtype=np.float32)
        if "clip_stage_emb_std" in sess else None,
        clip_stage_emb_attn=np.asarray(sess.get("clip_stage_emb_attn"), dtype=np.float32)
        if "clip_stage_emb_attn" in sess else None,
    )


def _fewshot_summary(
    emb: np.ndarray,
    blocks: Optional[Sequence[int]],
    sess: Mapping[str, Any],
    support_sizes: Sequence[int],
    seeds: Sequence[int],
    adapter_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    stage = np.asarray(sess["stage"], dtype=np.int64)
    sessions = np.asarray(sess["session_id"])
    logits = np.asarray(sess.get("stage_logits"), dtype=np.float32) if "stage_logits" in sess else None
    out: Dict[str, Any] = {}
    for support_size in support_sizes:
        runs = []
        for seed in seeds:
            support, query = _support_query_by_stage_sessions_per_class(stage, sessions, int(support_size), int(seed))
            runs.append(
                calibrated_stage_metrics(
                    emb,
                    stage,
                    support,
                    query,
                    stage_logits=logits,
                    semantic_prototypes=None,
                    num_classes=len(STAGE_NAMES),
                    feature_blocks=blocks,
                    **adapter_cfg,
                )
            )
        numeric = sorted({
            key for run in runs for key, value in run.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        })
        item: Dict[str, Any] = {
            "runs": runs,
            "support_size": int(support_size),
            "num_resamples": int(len(runs)),
            "support_mode": "sessions_per_class",
        }
        for key in numeric:
            vals = np.asarray([float(run.get(key, 0.0)) for run in runs], dtype=np.float64)
            item[key] = float(vals.mean())
            item[f"{key}_std"] = float(vals.std(ddof=0))
        out[str(int(support_size))] = item
    return out


def _per_stage_calibration_report(
    emb: np.ndarray,
    blocks: Optional[Sequence[int]],
    sess: Mapping[str, Any],
    support_size: int,
    seeds: Sequence[int],
    adapter_cfg: Mapping[str, Any],
    mode: str = "ridge",
) -> Dict[str, Any]:
    stage = np.asarray(sess["stage"], dtype=np.int64)
    sessions = np.asarray(sess["session_id"])
    logits = np.asarray(sess.get("stage_logits"), dtype=np.float32) if "stage_logits" in sess else None
    confusion = np.zeros((len(STAGE_NAMES), len(STAGE_NAMES)), dtype=np.int64)
    support_counts = np.zeros((len(STAGE_NAMES),), dtype=np.int64)
    query_counts = np.zeros((len(STAGE_NAMES),), dtype=np.int64)
    all_pred = []
    all_ref = []
    for seed in seeds:
        support, query = _support_query_by_stage_sessions_per_class(stage, sessions, int(support_size), int(seed))
        support_counts += np.bincount(stage[support], minlength=len(STAGE_NAMES)).astype(np.int64)
        query_counts += np.bincount(stage[query], minlength=len(STAGE_NAMES)).astype(np.int64)
        pred = calibrated_stage_predictions(
            emb,
            stage,
            support,
            query,
            stage_logits=logits,
            semantic_prototypes=None,
            num_classes=len(STAGE_NAMES),
            feature_blocks=blocks,
            **adapter_cfg,
        )
        ref = np.asarray(pred["ref"], dtype=np.int64)
        guess = np.asarray(pred.get(mode, pred.get("ridge")), dtype=np.int64)
        confusion += _confusion(guess, ref, len(STAGE_NAMES))
        all_pred.append(guess)
        all_ref.append(ref)
    pred_cat = np.concatenate(all_pred, axis=0) if all_pred else np.zeros((0,), dtype=np.int64)
    ref_cat = np.concatenate(all_ref, axis=0) if all_ref else np.zeros((0,), dtype=np.int64)
    return {
        "mode": mode,
        "support_size": int(support_size),
        "support_counts": {STAGE_NAMES[i]: int(v) for i, v in enumerate(support_counts) if int(v) > 0},
        "query_counts": {STAGE_NAMES[i]: int(v) for i, v in enumerate(query_counts) if int(v) > 0},
        "per_stage_f1": _per_stage_f1(pred_cat, ref_cat, len(STAGE_NAMES)),
        "confusion": confusion.tolist(),
    }


def _load_checkpoint_model(cfg: Mapping[str, Any], checkpoint: str, device: str) -> ProgramIntentModel:
    model = ProgramIntentModel(cfg).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt)
    current = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in current and tuple(v.shape) == tuple(current[k].shape)}
    model.load_state_dict(compatible, strict=False)
    skipped = len(set(state) - set(compatible))
    if skipped:
        print(f"[WARN] {Path(checkpoint).name}: skipped {skipped} incompatible tensors.")
    return model


def _collect_session_pack(
    cfg: Mapping[str, Any],
    model: ProgramIntentModel,
    split: str,
    device: str,
    max_batches: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    loader, _ = get_dataloader(
        cfg["data"],
        split=split,
        batch_size=int(cfg.get("training", {}).get("batch_size", 16)),
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
    )
    clip = _collect(model, loader, device, max_batches)
    sess = _aggregate_sessions(clip)
    if "stage_semantic_prototypes" in clip:
        sess["stage_semantic_prototypes"] = clip["stage_semantic_prototypes"]
    teacher_clip = _teacher_pack(clip)
    teacher_sess = None
    if teacher_clip is not None:
        teacher_sess = _aggregate_sessions(teacher_clip)
        if "stage_semantic_prototypes" in teacher_clip:
            teacher_sess["stage_semantic_prototypes"] = teacher_clip["stage_semantic_prototypes"]
    return clip, sess, teacher_sess


def _tune_hyperparams(
    train_sess: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    support_sizes: Sequence[int],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    views = _feature_views(train_sess, train_cfg)
    official = str(train_cfg.get("program_official_fewshot_view", "rich_embedding_token_hist"))
    if official not in views:
        official = "embedding_token_hist" if "embedding_token_hist" in views else "embedding"
    emb, blocks = views[official]
    tune_support = [int(x) for x in support_sizes if int(x) > 0]
    if not tune_support:
        tune_support = [1]
    tune_support = tune_support[: min(len(tune_support), 3)]
    tune_seeds = list(seeds[: min(len(seeds), 3)])
    base = _adapter_cfg(train_cfg)
    best_alpha = base["ridge_alpha"]
    best_score = -1.0
    for alpha in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        cfg = dict(base, ridge_alpha=float(alpha))
        vals = []
        for support in tune_support:
            vals.append(_fewshot_summary(emb, blocks, train_sess, [support], tune_seeds, cfg)[str(support)]["ridge_stage_macro_f1"])
        score = _safe_mean(vals)
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    best_l2 = base["logistic_l2"]
    best_log_score = -1.0
    for l2 in (0.001, 0.003, 0.01, 0.03, 0.1):
        cfg = dict(base, ridge_alpha=best_alpha, logistic_l2=float(l2))
        vals = []
        for support in tune_support:
            vals.append(_fewshot_summary(emb, blocks, train_sess, [support], tune_seeds, cfg)[str(support)]["logistic_stage_macro_f1"])
        score = _safe_mean(vals)
        if score > best_log_score:
            best_log_score = score
            best_l2 = float(l2)
    return {
        "adapter_overrides": {"ridge_alpha": best_alpha, "logistic_l2": best_l2},
        "train_pseudoheldout": {
            "feature_view": official,
            "support_sizes": tune_support,
            "seeds": tune_seeds,
            "ridge_score": best_score,
            "logistic_score": best_log_score,
        },
    }


def _split_report(
    sess: Mapping[str, Any],
    teacher_sess: Optional[Mapping[str, Any]],
    train_cfg: Mapping[str, Any],
    primary_tag_mask: np.ndarray,
    train_stage_mask: np.ndarray,
    split: str,
    support_sizes: Sequence[int],
    seeds: Sequence[int],
    adapter_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    views = _feature_views(sess, train_cfg)
    official = str(train_cfg.get("program_official_fewshot_view", "rich_embedding_token_hist"))
    if official not in views:
        official = "embedding_token_hist" if "embedding_token_hist" in views else "embedding"
    few_modes = {
        name: _fewshot_summary(emb, blocks, sess, support_sizes, seeds, adapter_cfg)
        for name, (emb, blocks) in views.items()
    }
    official_emb, official_blocks = views[official]
    official_support = max([int(x) for x in support_sizes if int(x) > 0] or [0])
    out: Dict[str, Any] = {
        "session": _metrics(sess, primary_tag_mask, train_stage_mask, split),
        "feature_views": {name: {"dim": int(emb.shape[1]), "blocks": list(blocks) if blocks else None} for name, (emb, blocks) in views.items()},
        "official_feature_view": official,
        "fewshot": few_modes,
        "official_per_stage": _per_stage_calibration_report(
            official_emb,
            official_blocks,
            sess,
            official_support,
            seeds,
            adapter_cfg,
            mode="ridge",
        ) if official_support > 0 else {},
    }
    if teacher_sess is not None:
        teacher_views = _feature_views(teacher_sess, train_cfg)
        teacher_official = official if official in teacher_views else ("embedding_token_hist" if "embedding_token_hist" in teacher_views else "embedding")
        teacher_few = {
            name: _fewshot_summary(emb, blocks, teacher_sess, support_sizes, seeds, adapter_cfg)
            for name, (emb, blocks) in teacher_views.items()
        }
        out["teacher"] = {
            "session": _metrics(teacher_sess, primary_tag_mask, train_stage_mask, split),
            "official_feature_view": teacher_official,
            "fewshot": teacher_few,
        }
        key = str(official_support)
        student_ridge = float(few_modes.get(official, {}).get(key, {}).get("ridge_stage_macro_f1", 0.0))
        teacher_ridge = float(teacher_few.get(teacher_official, {}).get(key, {}).get("ridge_stage_macro_f1", 0.0))
        out["learnability_gap"] = {
            "support_size": int(official_support),
            "student_ridge_f1": student_ridge,
            "teacher_ridge_f1": teacher_ridge,
            "absolute_gap": float(teacher_ridge - student_ridge),
            "student_teacher_ratio": float(student_ridge / max(teacher_ridge, 1e-8)),
            "teacher_supports_075_claim": bool(teacher_ridge >= 0.75),
        }
    return out


def _paper_rows(report: Mapping[str, Any]) -> list[Dict[str, Any]]:
    rows = []
    for ckpt_name, ckpt_report in report.items():
        for split, item in ckpt_report.get("splits", {}).items():
            official = item.get("official_feature_view", "embedding")
            few = item.get("fewshot", {}).get(official, {})
            support_key = str(max([int(k) for k in few.keys()] or [0]))
            row = {
                "checkpoint": ckpt_name,
                "split": split,
                "n_sessions": int(item.get("session", {}).get("n_samples", 0)),
                "student_session_stage_f1": float(item.get("session", {}).get("stage_macro_f1", 0.0)),
                "student_session_family_f1": float(item.get("session", {}).get("family_macro_f1", 0.0)),
                "student_session_primitive_f1": float(item.get("session", {}).get("primitive_macro_f1", 0.0)),
                "official_feature": official,
                "support_size": int(support_key),
                "student_ridge_f1": float(few.get(support_key, {}).get("ridge_stage_macro_f1", 0.0)),
                "student_logistic_f1": float(few.get(support_key, {}).get("logistic_stage_macro_f1", 0.0)),
                "student_ridge_proto_f1": float(few.get(support_key, {}).get("ridge_proto_ensemble_stage_macro_f1", 0.0)),
            }
            teacher = item.get("teacher", {})
            if teacher:
                toff = teacher.get("official_feature_view", official)
                tfew = teacher.get("fewshot", {}).get(toff, {})
                row.update({
                    "teacher_session_stage_f1": float(teacher.get("session", {}).get("stage_macro_f1", 0.0)),
                    "teacher_ridge_f1": float(tfew.get(support_key, {}).get("ridge_stage_macro_f1", 0.0)),
                    "teacher_logistic_f1": float(tfew.get(support_key, {}).get("logistic_stage_macro_f1", 0.0)),
                    "teacher_ridge_proto_f1": float(tfew.get(support_key, {}).get("ridge_proto_ensemble_stage_macro_f1", 0.0)),
                })
                row["student_teacher_ridge_gap"] = float(row["teacher_ridge_f1"] - row["student_ridge_f1"])
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Evidence-first program-intent calibration report")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--checkpoints", nargs="*", default=None)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--support-sizes", nargs="*", type=int, default=None)
    ap.add_argument("--fewshot-seeds", type=int, default=None)
    ap.add_argument("--skip-hparam-tuning", action="store_true")
    ap.add_argument("--hparam-max-batches", type=int, default=0)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["phase"] = "program_intent_v5"
    cfg.setdefault("data", {})["task"] = "program_intent_v5"
    cfg.setdefault("model", {})["type"] = "program_intent_v5"
    train_cfg = dict(cfg.get("training", {}) or {})
    eval_cfg = dict(cfg.get("eval", {}) or {})
    out_dir = Path(args.out_dir or train_cfg.get("save_dir", "checkpoints/intent_v7"))
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = args.checkpoints
    if not checkpoints:
        checkpoints = [
            str(out_dir / name)
            for name in ("best_f1.pt", "best_seen.pt", "best_fewshot_ridge.pt", "latest.pt")
            if (out_dir / name).exists()
        ]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {out_dir}")

    audit = audit_program_metadata(cfg["data"]["metadata_path"])
    primary_tag_mask = np.asarray(audit["primary_tag_mask"], dtype=bool)
    train_stage_mask = np.asarray(audit["train_stage_mask"], dtype=bool)
    support_sizes = args.support_sizes or list(eval_cfg.get("support_sizes", [1, 2, 4, 8, 16, 32]))
    support_sizes = [int(x) for x in support_sizes if int(x) >= 0]
    seed_count = max(int(args.fewshot_seeds if args.fewshot_seeds is not None else eval_cfg.get("fewshot_seeds", 10)), 1)
    base_seed = int(train_cfg.get("seed", 42))
    seeds = [base_seed + 1009 * i for i in range(seed_count)]
    splits = list(eval_cfg.get("splits", ["held_out_user", "held_out_stage", "held_out_user_stage"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    calibration_report: Dict[str, Any] = {}
    hparam_report: Dict[str, Any] = {}
    for ckpt_path in checkpoints:
        ckpt_name = Path(ckpt_path).stem
        print(f"\n[report] checkpoint={ckpt_path}")
        model = _load_checkpoint_model(cfg, ckpt_path, device)
        tuned = {"adapter_overrides": {}, "train_pseudoheldout": {"skipped": True}}
        if not args.skip_hparam_tuning:
            _, train_sess, _ = _collect_session_pack(cfg, model, "train", device, int(args.hparam_max_batches))
            tuned = _tune_hyperparams(train_sess, train_cfg, support_sizes, seeds)
        hparam_report[ckpt_name] = tuned
        adapter = _adapter_cfg(train_cfg, tuned.get("adapter_overrides", {}))
        ckpt_report = {
            "checkpoint_path": str(ckpt_path),
            "metadata_audit": audit,
            "hyperparameter_selection": tuned,
            "splits": {},
        }
        for split in splits:
            print(f"  collecting split={split}")
            _, sess, teacher_sess = _collect_session_pack(cfg, model, split, device, int(args.max_batches))
            ckpt_report["splits"][split] = _split_report(
                sess,
                teacher_sess,
                train_cfg,
                primary_tag_mask,
                train_stage_mask,
                split,
                support_sizes,
                seeds,
                adapter,
            )
        calibration_report[ckpt_name] = ckpt_report

    paper_tables = {
        "method": "program_intent_v5_evidence_first",
        "stage_count": len(STAGE_NAMES),
        "family_count": len(PROGRAM_FAMILIES),
        "primitive_count": len(PROGRAM_TAGS),
        "rows": _paper_rows(calibration_report),
    }
    learnability_report = {
        ckpt: {
            split: {
                "session": item.get("session", {}),
                "teacher_session": item.get("teacher", {}).get("session", {}),
                "learnability_gap": item.get("learnability_gap", {}),
                "official_per_stage": item.get("official_per_stage", {}),
            }
            for split, item in report.get("splits", {}).items()
        }
        for ckpt, report in calibration_report.items()
    }
    fewshot_curves = {
        ckpt: {
            split: item.get("fewshot", {})
            for split, item in report.get("splits", {}).items()
        }
        for ckpt, report in calibration_report.items()
    }
    outputs = {
        "calibration_report.json": calibration_report,
        "learnability_report.json": learnability_report,
        "fewshot_curves_full.json": fewshot_curves,
        "paper_tables.json": paper_tables,
    }
    for name, payload in outputs.items():
        path = out_dir / name
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_jsonable(payload), f, indent=2)
        print(f"  saved {path}")
    print(json.dumps(_jsonable(paper_tables), indent=2)[:8000])


if __name__ == "__main__":
    main()
