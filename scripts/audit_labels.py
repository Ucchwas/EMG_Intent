"""Audit the deterministic robust_v1 labeler over real emg2pose sessions.

Samples a subset of sessions from `.intent_cache/_session_meta.json`, computes
per-session (p5, p95) calibration on the fly from the cached pose, strides
1-second windows at 30 Hz pose rate, runs `derive_factors` on each window, and
reports:

  * Per-factor class distributions (fractions).
  * Per-finger median-flex percentiles (p10/25/50/75/90) aggregated over the
    sampled windows — used to choose HANDSHAPE / FINGERS thresholds.
  * Endpoint-change percentiles — used to choose robust MOTION / ACTIVITY
    thresholds.
  * Legacy v7 SPEED class distribution for comparison.

Run:
    python scripts/audit_labels.py --num-sessions 200 [--stride-sec 1.0]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.label_generator import (
    FACTOR2IDX,
    IDX2FACTOR,
    LABEL_THRESHOLDS,
    NUM_JOINTS,
    SessionCalibration,
    compute_session_calibration,
    derive_factors,
    normalize_pose,
    per_finger_flexion,
)
from data.vocab import PROGRAM_KEYS

DEFAULT_META = "data/emg2pose_data/.intent_cache/_session_meta.json"
POSE_RATE = 30.0
WINDOW_SEC = 1.0


def resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)


def load_session(entry: dict):
    pose_path = resolve(entry["pose_cache_path"])
    valid_path = resolve(entry["valid_cache_path"])
    if not os.path.exists(pose_path) or not os.path.exists(valid_path):
        return None
    pose = np.load(pose_path).astype(np.float32)
    valid = np.load(valid_path).astype(bool)
    if pose.ndim != 2 or pose.shape[1] != NUM_JOINTS:
        return None
    if pose.shape[0] != valid.shape[0]:
        n = min(pose.shape[0], valid.shape[0])
        pose = pose[:n]
        valid = valid[:n]
    return pose, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--num-sessions", type=int, default=300)
    ap.add_argument("--stride-sec", type=float, default=1.0)
    ap.add_argument("--max-windows-per-session", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta_path = resolve(args.meta)
    with open(meta_path) as f:
        meta = json.load(f)
    all_keys = list(meta.keys())
    rng = random.Random(args.seed)
    rng.shuffle(all_keys)
    sampled_keys = all_keys[: args.num_sessions]

    window_len = int(round(WINDOW_SEC * POSE_RATE))
    stride = max(1, int(round(args.stride_sec * POSE_RATE)))

    class_counts = {k: Counter() for k in PROGRAM_KEYS}
    legacy_speed_counts = Counter()
    finger_flex_samples = []  # (5,) per window
    delta_samples = []        # robust endpoint mean delta per window
    activity_samples = []     # robust endpoint mean absolute delta per window
    velocity_samples = []     # legacy signed velocity per window
    n_windows = 0
    n_sessions_used = 0

    for key in sampled_keys:
        entry = meta[key]
        loaded = load_session(entry)
        if loaded is None:
            continue
        pose, valid = loaded
        if valid.sum() < 200:
            continue

        calibration = compute_session_calibration(pose, valid)
        n_sessions_used += 1

        # Slide 1-s windows
        windows_this_session = 0
        T = pose.shape[0]
        starts = list(range(0, T - window_len + 1, stride))
        rng.shuffle(starts)
        for start in starts:
            if windows_this_session >= args.max_windows_per_session:
                break
            end = start + window_len
            if not valid[start:end].all():
                continue
            window = pose[start:end]

            factors = derive_factors(window, calibration, window_sec=WINDOW_SEC)
            class_counts["HANDSHAPE"][factors.handshape] += 1
            class_counts["FINGERS"][factors.fingers] += 1
            class_counts["MOTION"][factors.motion] += 1
            class_counts["ACTIVITY"][factors.activity] += 1
            legacy_speed_counts[factors.speed] += 1

            # Histogram samples
            pose_normed = normalize_pose(window, calibration)
            ff = per_finger_flexion(pose_normed)  # (T, 5)
            median_ff = np.median(ff, axis=0)
            finger_flex_samples.append(median_ff)

            mean_flex_traj = ff.mean(axis=1)
            velocity = float((mean_flex_traj[-1] - mean_flex_traj[0]) / WINDOW_SEC)
            velocity_samples.append(velocity)
            edge = max(1, int(round(0.20 * ff.shape[0])))
            early = np.median(ff[:edge], axis=0)
            late = np.median(ff[-edge:], axis=0)
            delta = late - early
            delta_samples.append(float(delta.mean()))
            activity_samples.append(float(np.abs(delta).mean()))

            n_windows += 1
            windows_this_session += 1

    print(f"sessions attempted: {len(sampled_keys)}")
    print(f"sessions used:      {n_sessions_used}")
    print(f"total windows:      {n_windows}")
    print()

    if n_windows == 0:
        print("no windows — nothing to audit")
        return

    # --- Class distributions
    for factor in PROGRAM_KEYS:
        print(f"{factor}:")
        idx2name = IDX2FACTOR[factor]
        total = sum(class_counts[factor].values())
        rows = sorted(class_counts[factor].items(), key=lambda kv: -kv[1])
        for idx, n in rows:
            name = idx2name[idx]
            print(f"  {name:<14} {n/total:>7.2%}   ({n})")
        # Also report any class with zero count
        for idx, name in idx2name.items():
            if idx not in class_counts[factor]:
                print(f"  {name:<14} {0.0:>7.2%}   (0)  <ZERO>")
        print()

    print("LEGACY_V7 SPEED:")
    total = sum(legacy_speed_counts.values())
    for idx, name in IDX2FACTOR["SPEED"].items():
        n = legacy_speed_counts.get(idx, 0)
        print(f"  {name:<14} {n/total:>7.2%}   ({n})" if total else f"  {name:<14} {0.0:>7.2%}   (0)")
    print()

    # --- Histograms
    finger_flex = np.asarray(finger_flex_samples, dtype=np.float32)  # (W, 5)
    velocity = np.asarray(velocity_samples, dtype=np.float32)         # (W,)
    abs_velocity = np.abs(velocity)
    delta = np.asarray(delta_samples, dtype=np.float32)
    activity = np.asarray(activity_samples, dtype=np.float32)

    finger_names = ("thumb", "index", "middle", "ring", "little")
    pcts = [5, 10, 25, 50, 75, 90, 95]
    print("per-finger median-flex percentiles (normalized):")
    header = "           " + "   ".join(f"p{p}" for p in pcts)
    print(header)
    for fi, name in enumerate(finger_names):
        vals = np.percentile(finger_flex[:, fi], pcts)
        row = "  ".join(f"{v:.3f}" for v in vals)
        print(f"  {name:<8} {row}")
    print()

    print("signed-velocity percentiles (normalized flex / sec):")
    vals = np.percentile(velocity, pcts)
    print("  " + "   ".join(f"p{p}={v:+.3f}" for p, v in zip(pcts, vals)))

    print("abs-velocity percentiles:")
    vals = np.percentile(abs_velocity, pcts)
    print("  " + "   ".join(f"p{p}={v:.3f}" for p, v in zip(pcts, vals)))
    print()

    print("robust endpoint mean-delta percentiles:")
    vals = np.percentile(delta, pcts)
    print("  " + "   ".join(f"p{p}={v:+.3f}" for p, v in zip(pcts, vals)))
    print("robust endpoint activity-magnitude percentiles:")
    vals = np.percentile(activity, pcts)
    print("  " + "   ".join(f"p{p}={v:.3f}" for p, v in zip(pcts, vals)))
    print()

    # Aggregate mean-flex / std-flex over windows (for FINGERS 'all' tuning)
    mean_across_fingers = finger_flex.mean(axis=1)
    std_across_fingers = finger_flex.std(axis=1)
    print("window mean-flex percentiles:")
    print("  " + "   ".join(f"p{p}={v:.3f}" for p, v in zip(pcts, np.percentile(mean_across_fingers, pcts))))
    print("window std-flex percentiles:")
    print("  " + "   ".join(f"p{p}={v:.3f}" for p, v in zip(pcts, np.percentile(std_across_fingers, pcts))))
    print()

    print("active thresholds:")
    for k, v in LABEL_THRESHOLDS.items():
        print(f"  {k:<32} {v}")


if __name__ == "__main__":
    main()
