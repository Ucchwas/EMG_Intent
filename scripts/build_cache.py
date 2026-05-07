"""Build the per-session EMG/pose cache and session metadata for EMG intent training.

Writes three things per session (all reusable across runs):

  1. Filtered EMG cache — bandpass + notch + clipped, shape (T_emg, 16), float32
     at `.emg_cache_bp{lo}-{hi}_n{notch}/<session_id>.npy`.

  2. Downsampled pose cache — shape (T_pose, 20), float32, clipped to [-3.2, 3.2]
     at `.intent_cache/pose/<session_id>.npy`.

  3. Pose valid mask — shape (T_pose,), uint8, at `.intent_cache/valid/<session_id>.npy`.

And one global manifest per cache:

  * `_session_meta.json` with per-session entries containing:
      - session_id, user, stage, side, split
      - T_emg, T_pose, num_channels, num_joints, pose_valid_fraction
      - pose_p5, pose_p95 — shape (20,) lists — **session-relative calibration**
        used by `data/label_generator.derive_factors` to normalize pose into
        [0, 1] before applying fixed thresholds.
      - emg_cache_path, pose_cache_path, valid_cache_path

The session_meta.json is the single source of truth for the dataset — no
per-window manifest is produced. Windowing happens on the fly in `data/dataset.py`.

Usage:
    python scripts/build_cache.py --config configs/baseline.yaml [--workers N] [--force]
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, Optional

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.label_generator import compute_session_calibration, LABELER_VERSION, NUM_JOINTS
from utils.preprocessing import preprocess

CACHE_VERSION = "intent_cache_v2"


# ---------------------------------------------------------------------------
# Path helpers

def _emg_cache_dir(data_root: str, bp_low: float, bp_high: float, notch: float) -> str:
    cache_id = f"bp{bp_low}-{bp_high}_n{notch}"
    d = os.path.join(data_root, f".emg_cache_{cache_id}")
    os.makedirs(d, exist_ok=True)
    return d


def _intent_cache_dir(data_root: str, cache_version: str) -> str:
    name = cache_version if cache_version.startswith(".") else f".{cache_version}"
    d = os.path.join(data_root, name)
    os.makedirs(os.path.join(d, "pose"), exist_ok=True)
    os.makedirs(os.path.join(d, "valid"), exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Metadata loading — users, stages, splits from the official emg2pose CSV

def _load_metadata(csv_path: str) -> Dict[str, dict]:
    """Parse metadata.csv into {session_id → {user, stage, side, split}}."""
    info: Dict[str, dict] = {}
    if not csv_path or not os.path.exists(csv_path):
        return info
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row.get("filename", "").strip() or row.get("session", "").strip()
            if not sid:
                continue
            if sid.endswith((".h5", ".hdf5")):
                sid = os.path.splitext(sid)[0]
            hu = row.get("held_out_user", "").strip() == "True"
            hs = row.get("held_out_stage", "").strip() == "True"
            if hu and hs:
                split = "held_out_user_stage"
            elif hu:
                split = "held_out_user"
            elif hs:
                split = "held_out_stage"
            else:
                split = "train"
            info[sid] = {
                "user": row.get("user", "unknown").strip() or "unknown",
                "stage": row.get("stage", "unknown").strip() or "unknown",
                "side": row.get("side", "unknown").strip() or "unknown",
                "moving_hand": row.get("moving_hand", "both").strip() or "both",
                "split": split,
            }
    return info


# ---------------------------------------------------------------------------
# HDF5 reader (reused from the old dataset, inlined here to avoid circular import)

def _read_emg2pose_hdf5(path: str):
    import h5py
    try:
        with h5py.File(path, "r") as f:
            if "emg2pose" in f and isinstance(f["emg2pose"], h5py.Group):
                grp = f["emg2pose"]
                timeseries = grp["timeseries"] if "timeseries" in grp else None
                if timeseries is not None and hasattr(timeseries, "dtype") and timeseries.dtype.names:
                    emg_arr = np.asarray(timeseries["emg"], dtype=np.float32)
                    pose_arr = np.asarray(timeseries["joint_angles"], dtype=np.float32)
                else:
                    emg_arr = np.asarray(grp["emg"], dtype=np.float32)
                    pose_arr = np.asarray(grp["joint_angles"], dtype=np.float32)
            else:
                emg_arr = np.asarray(f["emg"], dtype=np.float32)
                pose_arr = np.asarray(f["joint_angles"], dtype=np.float32)
    except Exception as exc:
        return None, None, None, str(exc)

    # emg is (T, C) or (C, T); normalize to (C, T) with C = 16
    if emg_arr.ndim != 2:
        return None, None, None, f"bad emg ndim {emg_arr.ndim}"
    if emg_arr.shape[0] != 16 and emg_arr.shape[1] == 16:
        emg_arr = emg_arr.T
    if emg_arr.shape[0] != 16:
        return None, None, None, f"bad emg channel count {emg_arr.shape}"

    if pose_arr.ndim != 2 or (pose_arr.shape[1] != NUM_JOINTS and pose_arr.shape[0] != NUM_JOINTS):
        return None, None, None, f"bad pose shape {pose_arr.shape}"
    if pose_arr.shape[1] != NUM_JOINTS:
        pose_arr = pose_arr.T
    if pose_arr.shape[1] != NUM_JOINTS:
        return None, None, None, f"bad pose joints {pose_arr.shape}"

    return emg_arr, pose_arr, os.path.splitext(os.path.basename(path))[0], None


# ---------------------------------------------------------------------------
# Per-session worker — either reuses existing caches or rebuilds them, then
# computes session calibration from the pose cache.

def _validate_emg_cache(path: str, expected_t: int, expected_c: int) -> bool:
    if not os.path.exists(path):
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        if arr.shape != (expected_t, expected_c):
            return False
        sample = np.asarray(arr[: min(512, arr.shape[0])], dtype=np.float32)
        if not np.isfinite(sample).all():
            return False
        if np.max(np.abs(sample)) > 20:
            return False
        return True
    except Exception:
        return False


def _process_one_session(args):
    (fpath, emg_cache_dir, intent_cache_dir,
     emg_fs, pose_fs, bp_low, bp_high, notch, force) = args
    fname = os.path.basename(fpath)
    session_id = os.path.splitext(fname)[0]

    emg_cache_path = os.path.join(emg_cache_dir, f"{session_id}.npy")
    pose_cache_path = os.path.join(intent_cache_dir, "pose", f"{session_id}.npy")
    valid_cache_path = os.path.join(intent_cache_dir, "valid", f"{session_id}.npy")

    # Try to reuse existing caches first — big time saver for re-runs.
    reuse = (
        not force
        and os.path.exists(pose_cache_path)
        and os.path.exists(valid_cache_path)
    )
    if reuse:
        try:
            pose_ds = np.load(pose_cache_path, mmap_mode="r")
            valid_mask = np.load(valid_cache_path, mmap_mode="r")
            t_pose = int(pose_ds.shape[0])
            num_joints = int(pose_ds.shape[1])
            # We need T_emg to fill metadata. Probe the HDF5 quickly only if the
            # EMG cache exists so we can read its shape cheaply; otherwise fall
            # through to the full rebuild path.
            if os.path.exists(emg_cache_path):
                emg_memmap = np.load(emg_cache_path, mmap_mode="r")
                t_emg = int(emg_memmap.shape[0])
                num_channels = int(emg_memmap.shape[1])
            else:
                reuse = False
        except Exception:
            reuse = False

    if not reuse:
        emg_raw, pose_raw, resolved_id, err = _read_emg2pose_hdf5(fpath)
        if emg_raw is None:
            return fname, None, err
        session_id = resolved_id or session_id
        emg_cache_path = os.path.join(emg_cache_dir, f"{session_id}.npy")
        pose_cache_path = os.path.join(intent_cache_dir, "pose", f"{session_id}.npy")
        valid_cache_path = os.path.join(intent_cache_dir, "valid", f"{session_id}.npy")

        t_emg = int(emg_raw.shape[1])
        num_channels = int(emg_raw.shape[0])

        # Downsample pose from emg rate to pose rate if needed.
        if pose_raw.shape[0] == t_emg:
            step = max(int(round(emg_fs / pose_fs)), 1)
            pose_ds = pose_raw[::step]
        else:
            pose_ds = pose_raw
        pose_ds = np.asarray(pose_ds, dtype=np.float32)
        valid_mask = np.isfinite(pose_ds).all(axis=1).astype(np.uint8)
        pose_ds = np.nan_to_num(pose_ds, nan=0.0, posinf=3.2, neginf=-3.2)
        pose_ds = np.clip(pose_ds, -3.2, 3.2).astype(np.float32)

        if not _validate_emg_cache(emg_cache_path, t_emg, num_channels):
            emg_proc = preprocess(emg_raw, emg_fs, bp_low, bp_high, notch)
            emg_proc = np.nan_to_num(emg_proc, nan=0.0, posinf=8.0, neginf=-8.0)
            emg_proc = np.clip(emg_proc, -8.0, 8.0).astype(np.float32)
            np.save(emg_cache_path, emg_proc.T)  # stored as (T_emg, C)

        np.save(pose_cache_path, pose_ds)
        np.save(valid_cache_path, valid_mask.astype(np.uint8))
        t_pose = int(pose_ds.shape[0])
        num_joints = int(pose_ds.shape[1])

    # Compute session calibration from the pose cache (using valid mask).
    pose_arr = np.asarray(pose_ds, dtype=np.float32)
    valid_bool = np.asarray(valid_mask, dtype=bool).reshape(-1)
    calibration = compute_session_calibration(pose_arr, valid_mask=valid_bool)

    meta = {
        "session_id": session_id,
        "T_emg": t_emg,
        "T_pose": t_pose,
        "num_channels": num_channels,
        "num_joints": num_joints,
        "emg_cache_path": emg_cache_path,
        "pose_cache_path": pose_cache_path,
        "valid_cache_path": valid_cache_path,
        "pose_valid_fraction": float(np.asarray(valid_mask, dtype=np.float32).mean()) if np.asarray(valid_mask).size else 0.0,
        "pose_p5": calibration.p5.tolist(),
        "pose_p95": calibration.p95.tolist(),
    }
    return fname, meta, None


# ---------------------------------------------------------------------------
# Main

def _validate_existing_cache(intent_cache_dir: str) -> bool:
    """Return True iff a usable `_session_meta.json` already exists."""
    meta_path = os.path.join(intent_cache_dir, "_session_meta.json")
    if not os.path.exists(meta_path):
        print(f"  [validate] missing: {meta_path}")
        return False
    try:
        with open(meta_path) as f:
            payload = json.load(f)
    except Exception as exc:
        print(f"  [validate] failed to parse {meta_path}: {exc}")
        return False
    sessions = payload.get("sessions") if isinstance(payload, dict) else None
    if not isinstance(sessions, dict) or not sessions:
        print(f"  [validate] no sessions in {meta_path}")
        return False
    # Spot-check: first entry must reference extant files + carry p5/p95.
    first = next(iter(sessions.values()))
    for key in ("pose_cache_path", "valid_cache_path", "emg_cache_path", "pose_p5", "pose_p95"):
        if key not in first:
            print(f"  [validate] first session missing key: {key}")
            return False
    for key in ("pose_cache_path", "valid_cache_path", "emg_cache_path"):
        path = first[key]
        if not os.path.isabs(path):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.path.join(project_root, path)
        if not os.path.exists(path):
            print(f"  [validate] missing referenced file: {path}")
            return False
    print(f"  [validate] OK — {len(sessions)} sessions in {meta_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Build per-session EMG/pose cache + calibration")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--workers", type=int, default=0, help="Parallel workers (0 → available CPUs, max 32)")
    parser.add_argument("--force", action="store_true", help="Rebuild caches even if they already exist")
    parser.add_argument("--validate-only", action="store_true", help="Only check existing cache; exit 0 if valid, 1 if not")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    data_root = data_cfg["root"]
    emg_fs = float(data_cfg.get("sample_rate", 2000))
    pose_fs = float(data_cfg.get("pose_rate", 60))
    bp_low = float(data_cfg.get("bandpass_low", 20.0))
    bp_high = float(data_cfg.get("bandpass_high", 500.0))
    notch = float(data_cfg.get("notch_freq", 60.0))

    emg_cache_dir = _emg_cache_dir(data_root, bp_low, bp_high, notch)
    intent_cache_dir = _intent_cache_dir(data_root, data_cfg.get("cache_version", CACHE_VERSION))

    if args.validate_only:
        ok = _validate_existing_cache(intent_cache_dir)
        sys.exit(0 if ok else 1)

    metadata_path = data_cfg.get("metadata_path")
    metadata_info = _load_metadata(metadata_path)

    h5_files = sorted(fname for fname in os.listdir(data_root) if fname.endswith((".h5", ".hdf5")))
    if not h5_files:
        print(f"[ERROR] No HDF5 files found in {data_root}", flush=True)
        sys.exit(1)

    n_workers = args.workers if args.workers > 0 else min(mp.cpu_count(), 32)
    print(f"\n  Building EMG/pose cache + session calibration")
    print(f"  Labeler version : {LABELER_VERSION}")
    print(f"  HDF5 files      : {len(h5_files)}")
    print(f"  EMG cache dir   : {emg_cache_dir}")
    print(f"  Intent cache dir: {intent_cache_dir}")
    print(f"  Workers         : {n_workers}")
    print(f"  Force rebuild   : {args.force}")

    tasks = [
        (os.path.join(data_root, fname), emg_cache_dir, intent_cache_dir,
         emg_fs, pose_fs, bp_low, bp_high, notch, args.force)
        for fname in h5_files
    ]

    session_meta: Dict[str, dict] = {}
    errors: Dict[str, str] = {}
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        for idx, (fname, meta, err) in enumerate(pool.imap_unordered(_process_one_session, tasks, chunksize=32), start=1):
            if meta is None:
                errors[fname] = err or "unknown error"
            else:
                session_meta[fname] = meta
            if idx % 500 == 0 or idx == len(h5_files):
                elapsed = time.time() - t0
                rate = idx / max(elapsed, 0.1)
                eta = (len(h5_files) - idx) / max(rate, 0.01)
                print(f"    [{idx:>6d}/{len(h5_files)}]  {elapsed:.0f}s elapsed  ~{eta:.0f}s remaining", flush=True)

    if errors:
        print(f"\n  [WARN] {len(errors)} session(s) failed to load:")
        for k, v in list(errors.items())[:10]:
            print(f"    {k}: {v}")
        if len(errors) > 10:
            print(f"    ... and {len(errors) - 10} more")

    # Attach metadata.csv info (user/stage/side/split) to each session entry.
    missing_meta = 0
    for fname, meta in session_meta.items():
        sid = meta["session_id"]
        info = metadata_info.get(sid)
        if info is None:
            info = {"user": "unknown", "stage": "unknown", "side": "unknown", "moving_hand": "both", "split": "train"}
            missing_meta += 1
        meta.update(info)

    if missing_meta:
        print(f"\n  [WARN] {missing_meta} session(s) missing metadata.csv entry; defaulted to 'train' split")

    # Save manifests.
    emg_meta_path = os.path.join(emg_cache_dir, "_session_meta.json")
    intent_meta_path = os.path.join(intent_cache_dir, "_session_meta.json")
    payload = {
        "cache_version": CACHE_VERSION,
        "labeler_version": LABELER_VERSION,
        "built_at": time.time(),
        "bandpass_low": bp_low,
        "bandpass_high": bp_high,
        "notch_freq": notch,
        "emg_fs": emg_fs,
        "pose_fs": pose_fs,
        "num_joints": NUM_JOINTS,
        "sessions": session_meta,
    }
    with open(emg_meta_path, "w") as f:
        json.dump(payload, f)
    with open(intent_meta_path, "w") as f:
        json.dump(payload, f)

    # Split summary
    split_counts = {}
    for meta in session_meta.values():
        split_counts[meta["split"]] = split_counts.get(meta["split"], 0) + 1

    print(f"\n  Session metadata saved:")
    print(f"    {emg_meta_path}")
    print(f"    {intent_meta_path}")
    print(f"\n  Sessions: {len(session_meta)}")
    for split in ("train", "held_out_user", "held_out_stage", "held_out_user_stage"):
        print(f"    {split:22s}: {split_counts.get(split, 0):>6d}")
    print(f"\n  Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
