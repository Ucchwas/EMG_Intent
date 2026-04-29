"""Audit train-only labeler scalars and propose deterministic thresholds.

This script does not run in `job_emg_v3.sh`; it is a reproducible helper for
refreshing `labeler.thresholds` in `configs/baseline.yaml` after cache changes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.label_generator import (
    INTENT_INDEX_ACTIVITY_MAG,
    INTENT_INDEX_MOTION_DELTA,
    INTENT_SLICE_MEDIAN_FINGER,
    LABEL_THRESHOLDS,
    SCALAR_INDEX_SPEED,
    SessionCalibration,
    compute_intent_state,
    compute_window_scalars,
    normalize_pose,
)
from data.vocab import PROGRAM_KEYS, VOCAB


def _resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)


def _class_fractions(
    states: np.ndarray,
    scalars: np.ndarray,
    thresholds: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, List[int]] = {k: [] for k in PROGRAM_KEYS}
    legacy_speed: List[int] = []
    for state, sc in zip(states, scalars):
        mf = state[INTENT_SLICE_MEDIAN_FINGER]
        mean_flex = float(mf.mean())
        min_flex = float(mf.min())
        std_flex = float(mf.std())
        motion_delta = float(state[INTENT_INDEX_MOTION_DELTA])
        activity_mag = float(state[INTENT_INDEX_ACTIVITY_MAG])
        speed = float(sc[SCALAR_INDEX_SPEED])
        hand = 0 if mean_flex < thresholds["hs_open_mean_flex_max"] else (
            1 if min_flex > thresholds["hs_grasp_min_flex_min"]
            and mean_flex > thresholds["hs_grasp_mean_flex_min"] else 2
        )
        fingers = 0 if (
            mean_flex > thresholds["fg_all_mean_min"]
            and std_flex < thresholds["fg_all_std_max"]
        ) else 1
        motion = 2 if abs(motion_delta) < thresholds["motion_delta_hold_max"] else (
            1 if motion_delta > 0 else 0
        )
        activity = 0 if activity_mag < thresholds["activity_move_min"] else 1
        speed_cls = 0 if speed < thresholds["sp_slow_max"] else 1
        out["HANDSHAPE"].append(hand)
        out["FINGERS"].append(fingers)
        out["MOTION"].append(motion)
        out["ACTIVITY"].append(activity)
        legacy_speed.append(speed_cls)
    frac = {
        key: {VOCAB[key][i]: float((np.asarray(vals) == i).mean()) for i in range(len(VOCAB[key]))}
        for key, vals in out.items()
    }
    frac["LEGACY_SPEED"] = {
        VOCAB["SPEED"][i]: float((np.asarray(legacy_speed) == i).mean())
        for i in range(len(VOCAB["SPEED"]))
    }
    return frac


def _write_config(path: str, thresholds: Dict[str, float]):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("labeler", {})["thresholds"] = {k: float(v) for k, v in thresholds.items()}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    ap = argparse.ArgumentParser(description="Calibrate deterministic intent label thresholds")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--sessions", type=int, default=800)
    ap.add_argument("--windows-per-session", type=int, default=120)
    ap.add_argument("--stride-sec", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-config", action="store_true")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    cache_version = str(data_cfg.get("cache_version", "pose_first_v1"))
    cache_dir = cache_version if cache_version.startswith(".") else f".{cache_version}"
    meta_path = _resolve(os.path.join(data_cfg["root"], cache_dir, "_session_meta.json"))
    with open(meta_path, encoding="utf-8") as f:
        sessions = json.load(f)["sessions"]

    rng = random.Random(args.seed)
    keys = [k for k, v in sessions.items() if v.get("split") == "train"]
    rng.shuffle(keys)
    keys = keys[: args.sessions]

    pose_rate = float(data_cfg.get("pose_rate", 60))
    window_sec = float(data_cfg.get("window_sec", 1.0))
    win = int(round(window_sec * pose_rate))
    stride = max(1, int(round(args.stride_sec * pose_rate)))
    states = []
    scalars = []
    for key in keys:
        entry = sessions[key]
        pose = np.load(_resolve(entry["pose_cache_path"]), mmap_mode="r")
        valid = np.load(_resolve(entry["valid_cache_path"]), mmap_mode="r").astype(bool)
        limit = min(len(pose), len(valid))
        starts = list(range(0, max(limit - win + 1, 0), stride))
        rng.shuffle(starts)
        cal = SessionCalibration(
            p5=np.asarray(entry["pose_p5"], dtype=np.float32),
            p95=np.asarray(entry["pose_p95"], dtype=np.float32),
        )
        kept = 0
        for start in starts:
            if kept >= args.windows_per_session:
                break
            if not valid[start:start + win].all():
                continue
            normed = normalize_pose(np.asarray(pose[start:start + win], dtype=np.float32), cal)
            states.append(compute_intent_state(normed, thresholds=LABEL_THRESHOLDS))
            scalars.append(compute_window_scalars(normed, window_sec=window_sec))
            kept += 1

    state_arr = np.asarray(states, dtype=np.float32)
    arr = np.asarray(scalars, dtype=np.float32)
    if arr.size == 0 or state_arr.size == 0:
        raise RuntimeError("No valid train windows found for calibration")

    median_finger = state_arr[:, INTENT_SLICE_MEDIAN_FINGER]
    mean_median = median_finger.mean(axis=1)
    min_median = median_finger.min(axis=1)
    std_median = median_finger.std(axis=1)
    motion_delta = state_arr[:, INTENT_INDEX_MOTION_DELTA]
    activity_mag = state_arr[:, INTENT_INDEX_ACTIVITY_MAG]
    thresholds = dict(LABEL_THRESHOLDS)
    thresholds.update({
        "hs_open_mean_flex_max": float(np.percentile(mean_median, 33.333)),
        "hs_grasp_min_flex_min": float(np.percentile(min_median, 55.0)),
        "hs_grasp_mean_flex_min": float(np.percentile(mean_median, 66.667)),
        "motion_delta_hold_max": float(np.percentile(np.abs(motion_delta), 33.333)),
        "activity_move_min": float(np.percentile(activity_mag, 50.0)),
        # Legacy v7 diagnostics still use these two thresholds.
        "mo_hold_abs_vel_max": float(np.percentile(np.abs(arr[:, 1]), 33.333)),
        "sp_slow_max": float(np.percentile(arr[:, SCALAR_INDEX_SPEED], 50.0)),
    })

    best = None
    for mean_thr in np.linspace(np.percentile(mean_median, 35), np.percentile(mean_median, 65), 31):
        for std_thr in np.linspace(np.percentile(std_median, 20), np.percentile(std_median, 70), 31):
            frac = float(((mean_median > mean_thr) & (std_median < std_thr)).mean())
            score = abs(frac - 0.5)
            if best is None or score < best[0]:
                best = (score, float(mean_thr), float(std_thr), frac)
    thresholds["fg_all_mean_min"] = best[1]
    thresholds["fg_all_std_max"] = best[2]

    print(f"sampled_windows: {state_arr.shape[0]}")
    print("thresholds:")
    for key in LABEL_THRESHOLDS:
        print(f"  {key}: {thresholds[key]:.4f}")
    print("class_fractions:")
    for factor, frac in _class_fractions(state_arr, arr, thresholds).items():
        print(f"  {factor}: " + " ".join(f"{k}={v:.3f}" for k, v in frac.items()))

    if args.write_config:
        _write_config(args.config, thresholds)
        print(f"updated: {args.config}")


if __name__ == "__main__":
    main()
