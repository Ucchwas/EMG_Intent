"""Audit robust_v1 MOTION/ACTIVITY threshold stability under trajectory noise.

Balanced thresholds are not automatically good research labels. If a tiny
trajectory perturbation flips many labels, the supervised model is asked to
learn boundary noise. This script searches MOTION hold and ACTIVITY moving
thresholds for a better stability-vs-balance tradeoff.

Run:
    python scripts/audit_threshold_stability.py --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Iterable, Mapping

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.label_generator import (
    INTENT_INDEX_ACTIVITY_MAG,
    INTENT_INDEX_MOTION_DELTA,
    labeler_from_finger_trajectory_batch,
    resolve_label_thresholds,
)
from data.vocab import VOCAB
from scripts.train import data_cfg_with_labeler


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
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


def _collect(data_cfg: Mapping[str, object], split: str, batch_size: int, max_batches: int):
    loader, _ = get_dataloader(dict(data_cfg), split=split, batch_size=batch_size, num_workers=0)
    fingers, states = [], []
    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        mask = batch.get("window_mask")
        mask_np = mask.reshape(-1).cpu().numpy().astype(bool) if hasattr(mask, "reshape") else None
        finger_t = batch["finger_target_normed"].float().cpu()
        state_t = batch["intent_state_targets"].float().cpu()
        if finger_t.dim() == 4:
            finger_t = finger_t.reshape(-1, finger_t.shape[-2], finger_t.shape[-1])
            state_t = state_t.reshape(-1, state_t.shape[-1])
            if mask_np is not None:
                finger_t = finger_t[mask_np]
                state_t = state_t[mask_np]
        finger = finger_t.numpy().transpose(0, 2, 1)
        fingers.append(finger)
        states.append(state_t.numpy())
    if not fingers:
        raise RuntimeError(f"No windows collected for split {split}")
    return np.concatenate(fingers, axis=0), np.concatenate(states, axis=0)


def _noisy_versions(fingers: np.ndarray, sigmas: Iterable[float], repeats: int) -> Dict[float, list[np.ndarray]]:
    out: Dict[float, list[np.ndarray]] = {}
    for sigma in sigmas:
        arrs = []
        for rep in range(max(int(repeats), 1)):
            rng = np.random.default_rng(2026 + rep)
            arrs.append(
                np.clip(
                    fingers + rng.normal(0.0, float(sigma), fingers.shape).astype(np.float32),
                    0.0,
                    1.0,
                )
            )
        out[float(sigma)] = arrs
    return out


def _activity_balance(labels: np.ndarray) -> float:
    stable = float((labels == VOCAB["ACTIVITY"].index("stable")).mean())
    return 1.0 - abs(stable - 0.5) * 2.0


def _motion_balance(labels: np.ndarray) -> float:
    fracs = np.asarray([(labels == i).mean() for i in range(len(VOCAB["MOTION"]))], dtype=np.float64)
    return float(1.0 - np.abs(fracs - 1.0 / 3.0).sum() / (4.0 / 3.0))


def _score_factor(
    factor: str,
    clean_labels: np.ndarray,
    noisy_labels: list[np.ndarray],
    balance_weight: float,
) -> Dict[str, float]:
    num_classes = len(VOCAB[factor])
    f1s = [_macro_f1(noisy, clean_labels, num_classes) for noisy in noisy_labels]
    stability = float(np.mean(f1s))
    balance = _activity_balance(clean_labels) if factor == "ACTIVITY" else _motion_balance(clean_labels)
    return {
        "stability_f1": stability,
        "balance_score": balance,
        "score": stability + balance_weight * balance,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit stable robust_v1 MOTION/ACTIVITY label thresholds")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-batches", type=int, default=40)
    parser.add_argument("--noise-sigma", type=float, default=0.05)
    parser.add_argument("--noise-repeats", type=int, default=3)
    parser.add_argument("--balance-weight", type=float, default=0.20)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = data_cfg_with_labeler(cfg)
    thresholds = resolve_label_thresholds(data_cfg)
    window_sec = float(data_cfg.get("window_sec", 1.0))

    fingers, states = _collect(data_cfg, args.split, args.batch_size, args.max_batches)
    noisy_by_sigma = _noisy_versions(fingers, [args.noise_sigma], args.noise_repeats)
    noisy = noisy_by_sigma[float(args.noise_sigma)]

    print("\n==============================================================")
    print("  Threshold Stability Audit")
    print(f"  Config       : {args.config}")
    print(f"  Split        : {args.split}")
    print(f"  Samples      : {fingers.shape[0]}")
    print(f"  Noise sigma  : {args.noise_sigma}")
    print("==============================================================")

    activity_values = states[:, INTENT_INDEX_ACTIVITY_MAG]
    motion_values = np.abs(states[:, INTENT_INDEX_MOTION_DELTA])
    activity_candidates = np.percentile(activity_values, np.linspace(40, 90, 51))
    motion_candidates = np.percentile(motion_values, np.linspace(15, 65, 51))

    activity_rows = []
    for thr in activity_candidates:
        cand = dict(thresholds)
        cand["activity_move_min"] = float(thr)
        clean = labeler_from_finger_trajectory_batch(fingers, window_sec=window_sec, thresholds=cand)["ACTIVITY"]
        noisy_labels = [
            labeler_from_finger_trajectory_batch(arr, window_sec=window_sec, thresholds=cand)["ACTIVITY"]
            for arr in noisy
        ]
        scored = _score_factor("ACTIVITY", clean, noisy_labels, args.balance_weight)
        stable_frac = float((clean == VOCAB["ACTIVITY"].index("stable")).mean())
        activity_rows.append((scored["score"], float(thr), stable_frac, scored))

    motion_rows = []
    for thr in motion_candidates:
        cand = dict(thresholds)
        cand["motion_delta_hold_max"] = float(thr)
        clean = labeler_from_finger_trajectory_batch(fingers, window_sec=window_sec, thresholds=cand)["MOTION"]
        noisy_labels = [
            labeler_from_finger_trajectory_batch(arr, window_sec=window_sec, thresholds=cand)["MOTION"]
            for arr in noisy
        ]
        scored = _score_factor("MOTION", clean, noisy_labels, args.balance_weight)
        fracs = [float((clean == i).mean()) for i in range(len(VOCAB["MOTION"]))]
        motion_rows.append((scored["score"], float(thr), fracs, scored))

    print("\nCurrent thresholds:")
    print(f"  activity_move_min       : {thresholds['activity_move_min']:.4f}")
    print(f"  motion_delta_hold_max   : {thresholds['motion_delta_hold_max']:.4f}")

    print(f"\nTop ACTIVITY candidates (score = stability + {args.balance_weight} * balance):")
    for score, thr, stable_frac, scored in sorted(activity_rows, reverse=True)[: args.top_k]:
        print(
            f"  thr={thr:.4f} stable={stable_frac:.3f} "
            f"stability_f1={scored['stability_f1']:.3f} "
            f"balance={scored['balance_score']:.3f} score={score:.3f}"
        )

    print(f"\nTop MOTION candidates (score = stability + {args.balance_weight} * balance):")
    for score, thr, fracs, scored in sorted(motion_rows, reverse=True)[: args.top_k]:
        frac_txt = " ".join(f"{VOCAB['MOTION'][i]}={fracs[i]:.3f}" for i in range(len(fracs)))
        print(
            f"  thr={thr:.4f} {frac_txt} "
            f"stability_f1={scored['stability_f1']:.3f} "
            f"balance={scored['balance_score']:.3f} score={score:.3f}"
        )


if __name__ == "__main__":
    main()
