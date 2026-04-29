"""Learnability diagnostics for the v7 EMG intent labels.

This script is intentionally not another training run. It answers:

  * Are labels internally consistent with the scalar/finger labeler?
  * How stable are labels to realistic finger-trajectory noise?
  * If a checkpoint is provided, is it underfitting or failing to generalize?

Run:
    python scripts/diagnose_learnability.py --config configs/baseline.yaml \
        --checkpoint checkpoints/intent_v7/best_f1.pt --max-batches 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, Iterable, Mapping

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.intent_hierarchy import (
    HIER_INDEX_ACTIVITY_MAG,
    HIER_INDEX_MEAN_FLEX,
    HIER_INDEX_MOTION_DELTA,
    HIER_INDEX_SPREAD,
    HIER_SLICE_DELTA,
    HIER_SLICE_EARLY,
    HIER_SLICE_LATE,
    HIER_SLICE_MEDIAN,
    NUM_HIER_INTENT_TARGETS,
    decode_hierarchical_factors,
    hier_labeler_from_finger_trajectory_batch,
)
from data.label_generator import (
    legacy_labeler_from_finger_trajectory_batch,
    resolve_label_thresholds,
)
from data.vocab import LEGACY_PROGRAM_KEYS, PROGRAM_KEYS, VOCAB
from models.hierarchical_intent_model import HierarchicalIntentModel
from models.intent_model import EMGIntentModel
from models.primitive_intent_model import PrimitiveEMGIntentModel
from models.sequence_intent_model import SequenceEMGIntentModel
from scripts.evaluate import eval_split, load_checkpoint
from scripts.train import data_cfg_with_labeler


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS": "fingers_label",
    "MOTION": "motion_label",
    "ACTIVITY": "activity_label",
}


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    if pred.size == 0:
        return 0.0
    vals = []
    for c in range(num_classes):
        tp = int(((pred == c) & (ref == c)).sum())
        fp = int(((pred == c) & (ref != c)).sum())
        fn = int(((pred != c) & (ref == c)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        vals.append(0.0 if precision + recall == 0.0 else 2 * precision * recall / (precision + recall))
    return float(sum(vals) / max(len(vals), 1))


def _metrics(preds: Mapping[str, np.ndarray], refs: Mapping[str, np.ndarray]) -> Dict[str, object]:
    per_factor = {}
    for key in PROGRAM_KEYS:
        pred = preds[key]
        ref = refs[key]
        per_factor[key] = {
            "macro_f1": _macro_f1(pred, ref, len(VOCAB[key])),
            "accuracy": float((pred == ref).mean()) if pred.size else 0.0,
        }
    return {
        "mean_f1": float(np.mean([per_factor[k]["macro_f1"] for k in PROGRAM_KEYS])),
        "per_factor": per_factor,
    }


def _class_distribution(refs: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    out = {}
    for key in PROGRAM_KEYS:
        counts = Counter(refs[key].tolist())
        total = max(sum(counts.values()), 1)
        out[key] = {VOCAB[key][i]: float(counts.get(i, 0) / total) for i in range(len(VOCAB[key]))}
    return out


def _collect_split(
    cfg: Mapping[str, object],
    split: str,
    batch_size: int,
    num_workers: int,
    max_batches: int,
) -> Dict[str, object]:
    loader, _ = get_dataloader(dict(cfg), split=split, batch_size=batch_size, num_workers=num_workers)
    thresholds = resolve_label_thresholds(cfg)
    window_sec = float(cfg.get("window_sec", 1.0))

    refs = {k: [] for k in PROGRAM_KEYS}
    state_preds = {k: [] for k in PROGRAM_KEYS}
    finger_preds = {k: [] for k in PROGRAM_KEYS}
    legacy_finger_preds = {k: [] for k in LEGACY_PROGRAM_KEYS}
    legacy_refs = {k: [] for k in LEGACY_PROGRAM_KEYS}
    fingers = []
    hier_states = []
    n = 0

    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        mask = batch.get("window_mask")
        mask_np = mask.reshape(-1).cpu().numpy().astype(bool) if hasattr(mask, "reshape") else None
        intent_state_t = batch["intent_state_targets"].float().cpu()
        hier_t = batch.get("intent_state_v3", batch.get("hier_intent_targets")).float().cpu()
        primitive_t = batch["primitive_targets"].float().cpu()
        finger_t = batch["finger_target_normed"].float().cpu()
        if intent_state_t.dim() == 3:
            intent_state_t = intent_state_t.reshape(-1, intent_state_t.shape[-1])
            hier_t = hier_t.reshape(-1, hier_t.shape[-1])
            primitive_t = primitive_t.reshape(-1, primitive_t.shape[-1])
            finger_t = finger_t.reshape(-1, finger_t.shape[-2], finger_t.shape[-1])
            if mask_np is not None:
                intent_state_t = intent_state_t[mask_np]
                hier_t = hier_t[mask_np]
                primitive_t = primitive_t[mask_np]
                finger_t = finger_t[mask_np]
        intent_state = intent_state_t.numpy()
        hier_state = hier_t.numpy()
        finger_np = finger_t.numpy().transpose(0, 2, 1)
        decoded_s = decode_hierarchical_factors(hier_state, thresholds=thresholds)
        decoded_f = hier_labeler_from_finger_trajectory_batch(finger_np, thresholds=thresholds)
        decoded_legacy_f = legacy_labeler_from_finger_trajectory_batch(
            finger_np, window_sec=window_sec, thresholds=thresholds
        )
        for key in PROGRAM_KEYS:
            ref_t = batch[FACTOR_LABEL_KEYS[key]].cpu()
            if ref_t.dim() == 2:
                ref_t = ref_t.reshape(-1)
                if mask_np is not None:
                    ref_t = ref_t[mask_np]
            refs[key].append(ref_t.numpy())
            state_preds[key].append(decoded_s[key])
            finger_preds[key].append(decoded_f[key])
        for key in LEGACY_PROGRAM_KEYS:
            legacy_ref_t = batch[f"legacy_{key.lower()}_label"].cpu()
            if legacy_ref_t.dim() == 2:
                legacy_ref_t = legacy_ref_t.reshape(-1)
                if mask_np is not None:
                    legacy_ref_t = legacy_ref_t[mask_np]
            legacy_refs[key].append(legacy_ref_t.numpy())
            legacy_finger_preds[key].append(decoded_legacy_f[key])
        fingers.append(finger_np.astype(np.float32))
        hier_states.append(hier_state.astype(np.float32))
        n += int(intent_state.shape[0])

    refs_np = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.int64) for k, v in refs.items()}
    state_np = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.int64) for k, v in state_preds.items()}
    finger_np = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.int64) for k, v in finger_preds.items()}
    legacy_refs_np = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.int64) for k, v in legacy_refs.items()}
    legacy_finger_np = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.int64) for k, v in legacy_finger_preds.items()}
    fingers_np = np.concatenate(fingers, axis=0) if fingers else np.zeros((0, 1, 5), dtype=np.float32)
    hier_np = np.concatenate(hier_states, axis=0) if hier_states else np.zeros((0, NUM_HIER_INTENT_TARGETS), dtype=np.float32)

    return {
        "n_samples": n,
        "refs": refs_np,
        "finger_targets": fingers_np,
        "hier_intent_targets": hier_np,
        "class_distribution": _class_distribution(refs_np),
        "state_oracle": _metrics(state_np, refs_np),
        "finger_oracle": _metrics(finger_np, refs_np),
        "legacy_refs": legacy_refs_np,
        "legacy_finger_oracle": {
            "mean_f1": float(np.mean([
                _macro_f1(legacy_finger_np[k], legacy_refs_np[k], len(VOCAB[k]))
                for k in LEGACY_PROGRAM_KEYS
            ])),
            "per_factor": {
                k: {
                    "macro_f1": _macro_f1(legacy_finger_np[k], legacy_refs_np[k], len(VOCAB[k])),
                    "accuracy": float((legacy_finger_np[k] == legacy_refs_np[k]).mean()) if legacy_refs_np[k].size else 0.0,
                }
                for k in LEGACY_PROGRAM_KEYS
            },
        },
    }


def _noise_probe(
    hier_targets: np.ndarray,
    refs: Mapping[str, np.ndarray],
    thresholds: Mapping[str, float],
    window_sec: float,
    sigmas: Iterable[float],
    repeats: int = 3,
) -> Dict[str, object]:
    del window_sec
    out = {}
    if hier_targets.size == 0:
        return out

    def _consistent_hier_noise(base: np.ndarray, sigma_value: float, rng: np.random.Generator) -> np.ndarray:
        """Perturb posture/endpoints, then recompute dependent hierarchy fields."""
        noisy = np.array(base, dtype=np.float32, copy=True)
        median = noisy[:, HIER_SLICE_MEDIAN]
        early = noisy[:, HIER_SLICE_EARLY]
        late = noisy[:, HIER_SLICE_LATE]
        median = np.clip(
            median + rng.normal(0.0, sigma_value, median.shape).astype(np.float32),
            0.0,
            1.0,
        )
        early = np.clip(
            early + rng.normal(0.0, sigma_value, early.shape).astype(np.float32),
            0.0,
            1.0,
        )
        late = np.clip(
            late + rng.normal(0.0, sigma_value, late.shape).astype(np.float32),
            0.0,
            1.0,
        )
        delta = late - early
        noisy[:, HIER_SLICE_MEDIAN] = median
        noisy[:, HIER_SLICE_EARLY] = early
        noisy[:, HIER_SLICE_LATE] = late
        noisy[:, HIER_SLICE_DELTA] = delta
        noisy[:, HIER_INDEX_MEAN_FLEX] = median.mean(axis=1)
        noisy[:, HIER_INDEX_SPREAD] = median.std(axis=1)
        noisy[:, HIER_INDEX_MOTION_DELTA] = delta.mean(axis=1)
        noisy[:, HIER_INDEX_ACTIVITY_MAG] = np.abs(delta).mean(axis=1)
        return noisy

    for sigma in sigmas:
        per_repeat = []
        for rep in range(max(int(repeats), 1)):
            rng = np.random.default_rng(1009 + rep)
            noisy = _consistent_hier_noise(hier_targets, float(sigma), rng)
            pred = decode_hierarchical_factors(noisy, thresholds=thresholds)
            per_repeat.append(_metrics(pred, refs))
        per_factor = {}
        for key in PROGRAM_KEYS:
            vals = [r["per_factor"][key]["macro_f1"] for r in per_repeat]  # type: ignore[index]
            accs = [r["per_factor"][key]["accuracy"] for r in per_repeat]  # type: ignore[index]
            per_factor[key] = {
                "macro_f1": float(np.mean(vals)),
                "agreement": float(np.mean(accs)),
            }
        out[f"{float(sigma):.3f}"] = {
            "mean_f1": float(np.mean([per_factor[k]["macro_f1"] for k in PROGRAM_KEYS])),
            "per_factor": per_factor,
        }
    return out


def _checkpoint_eval(
    cfg: Mapping[str, object],
    checkpoint: str,
    splits: Iterable[str],
    batch_size: int,
    num_workers: int,
    max_batches: int,
    device: str,
) -> Dict[str, object]:
    data_cfg = data_cfg_with_labeler(dict(cfg))
    model_type = str(dict(cfg).get("model", {}).get("type", "")).lower()  # type: ignore[union-attr]
    sequence_training = bool(data_cfg.get("sequence_training", False)) or float(data_cfg.get("clip_sec", data_cfg.get("window_sec", 1.0))) > float(data_cfg.get("window_sec", 1.0)) + 1e-6
    if model_type in {"hierarchical", "hier_intent", "hier_intent_v1"}:
        model = HierarchicalIntentModel(cfg).to(device)  # type: ignore[arg-type]
    elif model_type == "primitive":
        model = PrimitiveEMGIntentModel(cfg).to(device)  # type: ignore[arg-type]
    else:
        model = (SequenceEMGIntentModel(cfg) if model_type == "sequence" or sequence_training else EMGIntentModel(cfg)).to(device)  # type: ignore[arg-type]
    load_checkpoint(model, checkpoint, device, use_ema=True)
    out = {}
    for split in splits:
        loader, _ = get_dataloader(data_cfg, split=split, batch_size=batch_size, num_workers=num_workers)
        result = eval_split(
            model,
            loader,
            split,
            device,
            use_amp=device.startswith("cuda"),
            max_batches=max_batches,
            mean_f1_exclude=set(),
        )
        out[split] = {
            "n_samples": result["n_samples"],
            "mean_f1": result["mean_f1"],
            "mean_posef1": result["mean_posef1"],
            "mean_ff1": result["mean_ff1"],
            "mean_sf1": result["mean_sf1"],
            "per_factor": {
                key: {
                    "f1": result["per_factor"][key]["f1"],
                    "accuracy": result["per_factor"][key]["accuracy"],
                }
                for key in PROGRAM_KEYS
            },
        }
    return out


def _print_oracle(split: str, result: Mapping[str, object]):
    print(f"\nSplit: {split}  n={result['n_samples']}")
    print("  class distribution:")
    dist = result["class_distribution"]  # type: ignore[index]
    for key in PROGRAM_KEYS:
        parts = "  ".join(f"{name}={frac:.2f}" for name, frac in dist[key].items())
        print(f"    {key:<10s} {parts}")
    for name in ("state_oracle", "finger_oracle", "legacy_finger_oracle"):
        m = result[name]  # type: ignore[index]
        print(f"  {name:<14s} mean_f1={m['mean_f1']:.4f}")
        keys = LEGACY_PROGRAM_KEYS if str(name).startswith("legacy") else PROGRAM_KEYS
        for key in keys:
            pf = m["per_factor"][key]  # type: ignore[index]
            print(f"    {key:<10s} F1={pf['macro_f1']:.4f} acc={pf['accuracy']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Diagnose EMG intent label learnability/ceiling")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default="", help="Optional checkpoint to evaluate on sampled splits")
    parser.add_argument("--splits", nargs="+", default=["train", "held_out_user", "held_out_stage", "held_out_user_stage"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--noise-sigmas", nargs="+", type=float, default=[0.02, 0.05, 0.10, 0.15, 0.18, 0.20])
    parser.add_argument("--noise-repeats", type=int, default=3)
    parser.add_argument("--out", default="checkpoints/intent_v7/diagnostics_learnability.json")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = data_cfg_with_labeler(cfg)
    thresholds = resolve_label_thresholds(data_cfg)
    window_sec = float(data_cfg.get("window_sec", 1.0))

    print("\n==============================================================")
    print("  EMG Intent Learnability Diagnostics")
    print(f"  Config      : {args.config}")
    print(f"  Splits      : {args.splits}")
    print(f"  Max batches : {args.max_batches}")
    print("==============================================================")

    results: Dict[str, object] = {"config": args.config, "splits": {}}
    for split in args.splits:
        collected = _collect_split(
            data_cfg,
            split=split,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
        )
        _print_oracle(split, collected)
        noise = _noise_probe(
            collected["hier_intent_targets"],  # type: ignore[arg-type]
            collected["refs"],  # type: ignore[arg-type]
            thresholds=thresholds,
            window_sec=window_sec,
            sigmas=args.noise_sigmas,
            repeats=args.noise_repeats,
        )
        print("  hierarchy-noise label stability:")
        for sigma, m in noise.items():
            parts = "  ".join(
                f"{k[:4]}={m['per_factor'][k]['macro_f1']:.3f}"  # type: ignore[index]
                for k in PROGRAM_KEYS
            )
            print(f"    sigma={sigma} mean_f1={m['mean_f1']:.3f}  {parts}")
        results["splits"][split] = {
            "n_samples": collected["n_samples"],
            "class_distribution": collected["class_distribution"],
            "state_oracle": collected["state_oracle"],
            "finger_oracle": collected["finger_oracle"],
            "legacy_finger_oracle": collected["legacy_finger_oracle"],
            "hierarchy_noise": noise,
            "finger_noise": noise,
        }

    if args.checkpoint:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\nCheckpoint diagnostic: {args.checkpoint} on {device}")
        ckpt_eval = _checkpoint_eval(
            cfg,
            checkpoint=args.checkpoint,
            splits=args.splits,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
            device=device,
        )
        for split, m in ckpt_eval.items():
            print(f"  {split:<22s} mean_f1={m['mean_f1']:.4f} "
                  f"poseF1={m['mean_posef1']:.4f} fF1={m['mean_ff1']:.4f} sF1={m['mean_sf1']:.4f}")
        results["checkpoint"] = args.checkpoint
        results["checkpoint_eval"] = ckpt_eval

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote diagnostics: {args.out}")


if __name__ == "__main__":
    main()
