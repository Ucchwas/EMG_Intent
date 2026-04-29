"""
PyTorch dataset + dataloader for the pose-first EMG intent pipeline.

The dataset returns **raw EMG windows + raw pose windows + session calibration**.
The 4-factor primary intent labels (HANDSHAPE/FINGERS/MOTION/ACTIVITY) are NOT
stored in the cache — they are derived lazily in `collate_fn` by calling
`data.label_generator.derive_factors_batch` on the batched pose windows, using
the per-session (p5, p95) normalization stored in `_session_meta.json`.
Legacy v7 SPEED labels are emitted separately for diagnostics only.

This is the core enabling change for the redesign: the exact same
`derive_factors` function is applied to GT pose at training time and to
predicted pose at evaluation time, so the labeler and the "classifier" cannot
drift. Editing `LABEL_THRESHOLDS` takes effect on the next batch — no cache
rebuild.

Cache formats supported:
  - v2 (new): top-level JSON has `{cache_version, ..., sessions: {fname: {...}}}`
    with per-session `pose_p5`, `pose_p95`, `split`, `user`, `stage`.
  - v1 (current on disk): flat `{fname: {T_emg, T_pose, emg_cache_path, ...}}`
    without calibration or split. Calibration is computed on the fly from the
    pose cache at init time; split/user/stage come from `metadata.csv`.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data.label_generator import (
    DEFAULT_JOINT_SCHEMA_20,
    FINGER_ORDER,
    NUM_JOINTS,
    NUM_SCALAR_TARGETS,
    SessionCalibration,
    compute_intent_state_batch,
    compute_session_calibration,
    compute_window_scalars_batch,
    derive_factors_batch,
    legacy_labeler_from_finger_trajectory_batch,
    resolve_label_thresholds,
    robust_soft_labels_batch,
    soft_labels_batch,
)
from data.intent_primitives import (
    compute_primitive_targets_batch,
    decode_factors_from_primitives,
    primitive_soft_labels_batch,
    primitive_to_intent_state,
)
from data.intent_hierarchy import (
    compute_hier_state_batch,
    decode_hierarchical_factors,
    direction_from_hier_state,
    hier_state_to_intent_state,
    hierarchical_soft_labels_batch,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from utils.preprocessing import preprocess

EMG_FS = 2000.0
POSE_FS = 60.0
VALID_SPLITS = ("train", "held_out_user", "held_out_stage", "held_out_user_stage")


def _resolve(path: str, project_root: Optional[str] = None) -> str:
    if os.path.isabs(path):
        return path
    if project_root is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_root, path)


def _load_split_map(metadata_path: Optional[str]) -> Dict[str, str]:
    """Parse metadata.csv → {session_id (no .h5 suffix) → split_name}."""
    if not metadata_path:
        return {}
    resolved = _resolve(metadata_path)
    if not os.path.exists(resolved):
        return {}
    out: Dict[str, str] = {}
    with open(resolved) as f:
        for row in csv.DictReader(f):
            sid = (row.get("filename") or row.get("session") or "").strip()
            if not sid:
                continue
            if sid.endswith((".h5", ".hdf5")):
                sid = os.path.splitext(sid)[0]
            hu = row.get("held_out_user", "").strip().lower() == "true"
            hs = row.get("held_out_stage", "").strip().lower() == "true"
            if hu and hs:
                split = "held_out_user_stage"
            elif hu:
                split = "held_out_user"
            elif hs:
                split = "held_out_stage"
            else:
                split = "train"
            out[sid] = split
    return out


def _load_user_stage_map(metadata_path: Optional[str]) -> Dict[str, Tuple[str, str, str]]:
    if not metadata_path:
        return {}
    resolved = _resolve(metadata_path)
    if not os.path.exists(resolved):
        return {}
    out: Dict[str, Tuple[str, str, str]] = {}
    with open(resolved) as f:
        for row in csv.DictReader(f):
            sid = (row.get("filename") or row.get("session") or "").strip()
            if not sid:
                continue
            if sid.endswith((".h5", ".hdf5")):
                sid = os.path.splitext(sid)[0]
            out[sid] = (
                (row.get("user") or "unknown").strip() or "unknown",
                (row.get("stage") or "unknown").strip() or "unknown",
                (row.get("side") or "unknown").strip() or "unknown",
            )
    return out


# ---------------------------------------------------------------------------
# Session record — one per usable session in the active split

@dataclass
class _SessionRecord:
    session_id: str
    emg_cache_path: str
    pose_cache_path: str
    valid_cache_path: str
    t_emg: int
    t_pose: int
    calibration: SessionCalibration
    split: str
    user: str
    stage: str
    side: str
    user_idx: int = 0
    stage_idx: int = 0
    side_idx: int = 0


def _load_session_meta(intent_cache_dir: str) -> Tuple[Dict[str, dict], Optional[dict]]:
    """Load session meta JSON; returns (sessions_dict, top_level_dict_or_None).

    - v2 schema → returns (payload["sessions"], payload).
    - v1 schema → returns (payload, None).
    """
    meta_path = os.path.join(intent_cache_dir, "_session_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Session meta not found: {meta_path}\n"
            f"Run: python scripts/build_cache.py --config <config.yaml>"
        )
    with open(meta_path) as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "sessions" in payload and isinstance(payload["sessions"], dict):
        return payload["sessions"], payload
    return payload, None


def _calibration_for(entry: dict, pose_cache_path: str, valid_cache_path: str) -> SessionCalibration:
    """Pull calibration from meta entry, or compute on the fly from the pose cache."""
    if "pose_p5" in entry and "pose_p95" in entry:
        return SessionCalibration(
            p5=np.asarray(entry["pose_p5"], dtype=np.float32),
            p95=np.asarray(entry["pose_p95"], dtype=np.float32),
        )
    pose = np.load(pose_cache_path, mmap_mode="r")
    valid = np.load(valid_cache_path, mmap_mode="r")
    return compute_session_calibration(
        np.asarray(pose, dtype=np.float32),
        valid_mask=np.asarray(valid, dtype=bool),
    )


# ---------------------------------------------------------------------------
# Dataset

class EMGIntentDataset:
    """Windowed EMG-to-pose dataset with lazy label derivation.

    Each __getitem__ returns:
        emg              : torch.float32 (C, emg_input_len)
        pose_label_window: np.float32    (T_label_pose, 20) — at pose_fs, used by labeler
        pose_target      : torch.float32 (20, T_target)    — at pose_target_hz, model target
        pose_valid       : torch.float32 (T_target,)       — valid mask on target
        pose_p5          : torch.float32 (20,)             — calibration
        pose_p95         : torch.float32 (20,)
        session_id       : str
        user_idx/stage_idx/side_idx : torch.long
    """

    VALID_SPLITS = frozenset(VALID_SPLITS)

    def __init__(self, cfg: dict, split: str = "train"):
        assert split in self.VALID_SPLITS, f"Unknown split '{split}'"
        self.cfg = cfg
        self.split = split

        self.data_root = cfg.get("root", "data/emg2pose_data")
        self.cache_version = str(cfg.get("cache_version", "intent_cache"))
        self.metadata_path = cfg.get("metadata_path")

        self.emg_fs = float(cfg.get("sample_rate", EMG_FS))
        self.pose_fs = float(cfg.get("pose_rate", POSE_FS))
        self.pose_target_hz = int(cfg.get("pose_target_hz", 30))
        self.num_channels = int(cfg.get("num_channels", 16))
        self.num_joints = int(cfg.get("num_joints", NUM_JOINTS))

        self.window_sec = float(cfg.get("window_sec", 1.0))
        self.context_before_sec = float(cfg.get("context_before_sec", 0.0))
        self.context_after_sec = float(cfg.get("context_after_sec", 0.0))

        self.bp_low = float(cfg.get("bandpass_low", 20.0))
        self.bp_high = float(cfg.get("bandpass_high", 500.0))
        self.notch = float(cfg.get("notch_freq", 60.0))
        self.input_clip_value = float(cfg.get("input_clip_value", 8.0))

        self.pose_min_valid_fraction = float(cfg.get("pose_min_valid_fraction", 0.80))
        self.confidence_min = float(cfg.get("confidence_min", 0.0))  # unused, kept for cfg compat
        self.session_balanced_sampling = bool(cfg.get("session_balanced_sampling", False))
        self.sampler_mode = str(cfg.get("sampler_mode", "uniform")).lower()
        clip_cfg = cfg.get("sampler_weight_clip", [0.25, 4.0])
        if isinstance(clip_cfg, (list, tuple)) and len(clip_cfg) >= 2:
            self.sampler_weight_clip = (float(clip_cfg[0]), float(clip_cfg[1]))
        else:
            c = float(clip_cfg)
            self.sampler_weight_clip = (1.0 / max(c, 1.0), max(c, 1.0))

        # Window sizing (in samples/frames)
        self.label_emg_len = int(round(self.window_sec * self.emg_fs))
        self.context_before_emg = int(round(self.context_before_sec * self.emg_fs))
        self.context_after_emg = int(round(self.context_after_sec * self.emg_fs))
        self.emg_input_len = self.label_emg_len + self.context_before_emg + self.context_after_emg
        self.label_pose_len = int(round(self.window_sec * self.pose_fs))
        self.pose_target_len = int(round(self.window_sec * self.pose_target_hz))

        # Strides (samples per step) at the EMG clock
        train_stride_sec = float(cfg.get("stride_sec", 0.5))
        eval_stride_sec = float(cfg.get("stride_sec_eval", 1.0))
        stride_sec = train_stride_sec if split == "train" else eval_stride_sec
        self.stride_sec = stride_sec
        self.stride_emg = max(1, int(round(stride_sec * self.emg_fs)))
        self.stride_pose = max(1, int(round(stride_sec * self.pose_fs)))

        # Augmentation (train only)
        aug_cfg = cfg.get("augmentation", {}) or {}
        self.augment = split == "train" and bool(aug_cfg)
        self.aug_noise_std = float(aug_cfg.get("noise_std", 0.0))
        self.aug_scale_range = aug_cfg.get("scale_range")
        self.aug_channel_drop_prob = float(aug_cfg.get("channel_drop_prob", 0.0))
        self.aug_channel_perm_prob = float(aug_cfg.get("channel_perm_prob", 0.0))
        # Time-domain augmentations
        self.aug_time_mask_prob = float(aug_cfg.get("time_mask_prob", 0.0))
        self.aug_time_mask_max_frac = float(aug_cfg.get("time_mask_max_frac", 0.0))
        self.aug_time_mask_count = int(aug_cfg.get("time_mask_count", 1))
        # Jitter the window start in the CONTEXT region only (never leaks into label window).
        # Expressed as a fraction of `context_before_sec`.
        self.aug_time_shift_frac = float(aug_cfg.get("time_shift_frac", 0.0))

        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.intent_cache_dir = self._intent_cache_dir()

        # Synthetic fallback (no real data) — used for unit / smoke tests.
        self.mode = str(cfg.get("mode", "real")).lower()
        self.sessions: List[_SessionRecord] = []
        self.window_session_idx = np.zeros((0,), dtype=np.int64)
        self.window_emg_start = np.zeros((0,), dtype=np.int64)
        self.window_pose_start = np.zeros((0,), dtype=np.int64)
        self.user_values: List[str] = ["unknown"]
        self.stage_values: List[str] = ["unknown"]
        self.side_values: List[str] = ["unknown"]

        if self.mode == "synthetic":
            self._build_synthetic(cfg)
        else:
            self._load_real(cfg)

        print(
            f"  [{split}] {len(self):,} windows over {len(self.sessions):,} sessions  "
            f"(emg={self.emg_input_len} samples @ {self.emg_fs:.0f}Hz, "
            f"pose_label={self.label_pose_len} frames @ {self.pose_fs:.0f}Hz, "
            f"pose_target={self.pose_target_len} frames @ {self.pose_target_hz}Hz, "
            f"stride={self.stride_sec}s)"
        )

    # ------------------------------------------------------------------ paths

    def _intent_cache_dir(self) -> str:
        name = self.cache_version if self.cache_version.startswith(".") else f".{self.cache_version}"
        return _resolve(os.path.join(self.data_root, name), self.project_root)

    # --------------------------------------------------------- real data load

    def _load_real(self, cfg: dict):
        sessions_meta, _ = _load_session_meta(self.intent_cache_dir)
        split_map = _load_split_map(self.metadata_path)
        us_map = _load_user_stage_map(self.metadata_path)

        user_set, stage_set, side_set = {"unknown"}, {"unknown"}, {"unknown"}
        usable: List[_SessionRecord] = []

        for fname, entry in sessions_meta.items():
            sid = entry.get("session_id") or os.path.splitext(fname)[0]
            if "split" in entry:
                sess_split = str(entry["split"])
            else:
                sess_split = split_map.get(sid, "train")
            if sess_split != self.split:
                continue

            if "user" in entry:
                user, stage, side = (
                    str(entry.get("user", "unknown")),
                    str(entry.get("stage", "unknown")),
                    str(entry.get("side", "unknown")),
                )
            else:
                user, stage, side = us_map.get(sid, ("unknown", "unknown", "unknown"))

            pose_cache_path = _resolve(entry["pose_cache_path"], self.project_root)
            valid_cache_path = _resolve(entry["valid_cache_path"], self.project_root)
            emg_cache_path = _resolve(entry["emg_cache_path"], self.project_root)
            if not (os.path.exists(pose_cache_path)
                    and os.path.exists(valid_cache_path)
                    and os.path.exists(emg_cache_path)):
                continue

            pose_valid_frac = float(entry.get("pose_valid_fraction", 1.0))
            if pose_valid_frac < self.pose_min_valid_fraction:
                continue

            calibration = _calibration_for(entry, pose_cache_path, valid_cache_path)

            rec = _SessionRecord(
                session_id=sid,
                emg_cache_path=emg_cache_path,
                pose_cache_path=pose_cache_path,
                valid_cache_path=valid_cache_path,
                t_emg=int(entry.get("T_emg", 0)),
                t_pose=int(entry.get("T_pose", 0)),
                calibration=calibration,
                split=sess_split,
                user=user,
                stage=stage,
                side=side,
            )
            usable.append(rec)
            user_set.add(user)
            stage_set.add(stage)
            side_set.add(side)

        if not usable:
            raise RuntimeError(
                f"No usable sessions for split '{self.split}' in {self.intent_cache_dir}. "
                f"Check metadata.csv and cache layout."
            )

        self.user_values = sorted(user_set)
        self.stage_values = sorted(stage_set)
        self.side_values = sorted(side_set)
        user_to_idx = {u: i for i, u in enumerate(self.user_values)}
        stage_to_idx = {s: i for i, s in enumerate(self.stage_values)}
        side_to_idx = {s: i for i, s in enumerate(self.side_values)}
        for rec in usable:
            rec.user_idx = user_to_idx.get(rec.user, 0)
            rec.stage_idx = stage_to_idx.get(rec.stage, 0)
            rec.side_idx = side_to_idx.get(rec.side, 0)

        # Stride windows over each session.
        session_ids_arr: List[int] = []
        emg_starts: List[int] = []
        pose_starts: List[int] = []

        # Align pose start to the label EMG window start (ignore pre-context for pose).
        pose_per_emg = self.pose_fs / self.emg_fs

        for sess_idx, rec in enumerate(usable):
            # Maximum valid EMG start so that [start - ctx_before, start + label + ctx_after] fits.
            min_emg_start = self.context_before_emg
            max_emg_start = rec.t_emg - self.label_emg_len - self.context_after_emg
            if max_emg_start < min_emg_start:
                continue
            # Pose window must also fit at the corresponding pose frame.
            starts = np.arange(min_emg_start, max_emg_start + 1, self.stride_emg, dtype=np.int64)
            if starts.size == 0:
                continue
            # Compute pose starts by mapping the EMG start to pose clock.
            pose_s = np.round(starts.astype(np.float64) * pose_per_emg).astype(np.int64)
            # Filter windows whose pose slice would overrun the pose cache.
            valid = pose_s + self.label_pose_len <= rec.t_pose
            starts = starts[valid]
            pose_s = pose_s[valid]
            if starts.size == 0:
                continue
            # Filter windows whose valid-mask is not fully valid (strict: every frame valid).
            valid_arr = np.asarray(np.load(rec.valid_cache_path, mmap_mode="r"), dtype=np.uint8)
            if valid_arr.shape[0] < self.label_pose_len:
                continue
            # Rolling "all valid" via cumsum: window [p, p+L) fully valid iff sum == L.
            cs = np.concatenate(([0], np.cumsum(valid_arr.astype(np.int64))))
            window_sums = cs[pose_s + self.label_pose_len] - cs[pose_s]
            keep = window_sums == self.label_pose_len
            starts = starts[keep]
            pose_s = pose_s[keep]
            if starts.size == 0:
                continue
            session_ids_arr.extend([sess_idx] * starts.size)
            emg_starts.extend(starts.tolist())
            pose_starts.extend(pose_s.tolist())

        self.sessions = usable
        self.window_session_idx = np.asarray(session_ids_arr, dtype=np.int64)
        self.window_emg_start = np.asarray(emg_starts, dtype=np.int64)
        self.window_pose_start = np.asarray(pose_starts, dtype=np.int64)

    # ----------------------------------------------------- synthetic fallback

    def _build_synthetic(self, cfg: dict):
        import tempfile
        n_sessions = int(cfg.get("n_synthetic_sessions", 4)) if self.split == "train" else int(cfg.get("n_synthetic_val_sessions", 2))
        seconds_per = float(cfg.get("synthetic_session_seconds", 10.0))
        seed_map = {"train": 0, "held_out_user": 1, "held_out_stage": 2, "held_out_user_stage": 3}
        rng = np.random.default_rng(seed_map[self.split])
        tmp_root = tempfile.mkdtemp(prefix=f"emg_intent_synth_{self.split}_")

        session_ids_arr: List[int] = []
        emg_starts: List[int] = []
        pose_starts: List[int] = []

        for sess_i in range(n_sessions):
            t_emg = int(seconds_per * self.emg_fs)
            t_pose = int(seconds_per * self.pose_fs)
            t_axis = np.linspace(0.0, seconds_per, t_emg, dtype=np.float32)
            emg = (rng.standard_normal((t_emg, self.num_channels)).astype(np.float32) * 0.3)
            for _ in range(int(seconds_per * 4)):
                ch = int(rng.integers(0, self.num_channels))
                freq = float(rng.uniform(60, 300))
                on = int(rng.integers(0, max(t_emg - 200, 1)))
                dur = int(rng.integers(40, 200))
                end = min(on + dur, t_emg)
                emg[on:end, ch] += np.sin(2 * np.pi * freq * t_axis[on:end]).astype(np.float32) * 0.8
            pose = np.zeros((t_pose, self.num_joints), dtype=np.float32)
            t_pose_axis = np.linspace(0.0, seconds_per, t_pose, dtype=np.float32)
            for j in range(self.num_joints):
                pose[:, j] = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 2.0) * t_pose_axis + rng.uniform(0, 6.28))
            valid = np.ones((t_pose,), dtype=np.uint8)

            emg_path = os.path.join(tmp_root, f"{sess_i}_emg.npy")
            pose_path = os.path.join(tmp_root, f"{sess_i}_pose.npy")
            valid_path = os.path.join(tmp_root, f"{sess_i}_valid.npy")
            np.save(emg_path, emg)
            np.save(pose_path, pose)
            np.save(valid_path, valid)

            calibration = compute_session_calibration(pose, valid_mask=valid.astype(bool))
            rec = _SessionRecord(
                session_id=f"synthetic_{self.split}_{sess_i:03d}",
                emg_cache_path=emg_path,
                pose_cache_path=pose_path,
                valid_cache_path=valid_path,
                t_emg=t_emg,
                t_pose=t_pose,
                calibration=calibration,
                split=self.split,
                user="synthetic",
                stage="synthetic",
                side="synthetic",
            )
            self.sessions.append(rec)

            min_emg_start = self.context_before_emg
            max_emg_start = t_emg - self.label_emg_len - self.context_after_emg
            starts = np.arange(min_emg_start, max_emg_start + 1, self.stride_emg, dtype=np.int64)
            pose_s = np.round(starts.astype(np.float64) * (self.pose_fs / self.emg_fs)).astype(np.int64)
            valid_mask = pose_s + self.label_pose_len <= t_pose
            starts = starts[valid_mask]
            pose_s = pose_s[valid_mask]
            session_ids_arr.extend([sess_i] * starts.size)
            emg_starts.extend(starts.tolist())
            pose_starts.extend(pose_s.tolist())

        self.user_values = ["synthetic"]
        self.stage_values = ["synthetic"]
        self.side_values = ["synthetic"]
        self.window_session_idx = np.asarray(session_ids_arr, dtype=np.int64)
        self.window_emg_start = np.asarray(emg_starts, dtype=np.int64)
        self.window_pose_start = np.asarray(pose_starts, dtype=np.int64)

    # ----------------------------------------------------------- augmentation

    def _augment_emg(self, emg):  # (C, T) torch
        import torch
        c, t = emg.shape
        if self.aug_noise_std > 0:
            emg = emg + torch.randn_like(emg) * self.aug_noise_std
        if self.aug_scale_range is not None:
            lo, hi = float(self.aug_scale_range[0]), float(self.aug_scale_range[1])
            emg = emg * torch.empty(c, 1).uniform_(lo, hi)
        if self.aug_channel_drop_prob > 0:
            mask = torch.bernoulli(torch.full((c, 1), 1.0 - self.aug_channel_drop_prob))
            emg = emg * mask
        if self.aug_channel_perm_prob > 0 and torch.rand(1).item() < self.aug_channel_perm_prob:
            shift = int(torch.randint(1, c, (1,)).item())
            emg = torch.roll(emg, shifts=shift, dims=0)
        # SpecAugment-style time masking: zero out N short contiguous spans.
        if self.aug_time_mask_prob > 0 and self.aug_time_mask_max_frac > 0:
            if torch.rand(1).item() < self.aug_time_mask_prob:
                max_span = max(1, int(t * self.aug_time_mask_max_frac))
                for _ in range(max(self.aug_time_mask_count, 1)):
                    span = int(torch.randint(1, max_span + 1, (1,)).item())
                    start = int(torch.randint(0, max(t - span, 1), (1,)).item())
                    emg[:, start:start + span] = 0.0
        return emg

    # -------------------------------------------------------- EMG slicing

    def _slice_emg(self, emg_mmap, label_emg_start: int):
        """Slice an (emg_input_len, C) window around the label start, with edge padding."""
        import torch
        total = self.emg_input_len
        src_start = max(label_emg_start - self.context_before_emg, 0)
        src_end = min(label_emg_start + self.label_emg_len + self.context_after_emg, emg_mmap.shape[0])
        window = np.asarray(emg_mmap[src_start:src_end], dtype=np.float32)
        left_pad = max(0, self.context_before_emg - label_emg_start)
        right_pad = max(0, total - (left_pad + window.shape[0]))
        if left_pad or right_pad:
            window = np.pad(window, ((left_pad, right_pad), (0, 0)), mode="edge")
        if window.shape[0] > total:
            window = window[:total]
        if window.shape[0] < total:
            window = np.pad(window, ((0, total - window.shape[0]), (0, 0)), mode="edge")
        emg_t = torch.from_numpy(np.ascontiguousarray(window.T))  # (C, T)
        clip = self.input_clip_value
        if clip > 0:
            emg_t = torch.nan_to_num(emg_t, nan=0.0, posinf=clip, neginf=-clip).clamp(min=-clip, max=clip)
        else:
            emg_t = torch.nan_to_num(emg_t, nan=0.0)
        return emg_t

    def _slice_emg_span(self, emg_mmap, emg_start: int, emg_len: int):
        """Slice a fixed EMG span as (C, emg_len), with edge padding."""
        import torch
        total = int(emg_len)
        src_start = max(int(emg_start), 0)
        src_end = min(int(emg_start) + total, emg_mmap.shape[0])
        window = np.asarray(emg_mmap[src_start:src_end], dtype=np.float32)
        left_pad = max(0, -int(emg_start))
        right_pad = max(0, total - (left_pad + window.shape[0]))
        if left_pad or right_pad:
            window = np.pad(window, ((left_pad, right_pad), (0, 0)), mode="edge")
        if window.shape[0] > total:
            window = window[:total]
        if window.shape[0] < total:
            window = np.pad(window, ((0, total - window.shape[0]), (0, 0)), mode="edge")
        emg_t = torch.from_numpy(np.ascontiguousarray(window.T))
        clip = self.input_clip_value
        if clip > 0:
            emg_t = torch.nan_to_num(emg_t, nan=0.0, posinf=clip, neginf=-clip).clamp(min=-clip, max=clip)
        else:
            emg_t = torch.nan_to_num(emg_t, nan=0.0)
        return emg_t

    def _resample_pose_to_target(self, pose_label: np.ndarray):
        """Resample (T_label, 20) → (20, T_target) float tensor."""
        import torch
        import torch.nn.functional as F
        pose_t = torch.from_numpy(np.ascontiguousarray(pose_label.T.astype(np.float32)))  # (20, T_label)
        if pose_t.shape[1] == self.pose_target_len:
            return pose_t
        pose_t = F.interpolate(pose_t.unsqueeze(0), size=self.pose_target_len, mode="linear", align_corners=False).squeeze(0)
        return pose_t

    def _resample_valid_to_target(self, valid_label: np.ndarray):
        import torch
        import torch.nn.functional as F
        v = torch.from_numpy(valid_label.astype(np.float32)).view(1, 1, -1)
        if v.shape[-1] == self.pose_target_len:
            return v.view(-1)
        return F.interpolate(v, size=self.pose_target_len, mode="nearest").view(-1)

    # ---------------------------------------------------------------- torch API

    def __len__(self) -> int:
        return int(self.window_session_idx.shape[0])

    def __getitem__(self, idx: int) -> dict:
        import torch
        sess_idx = int(self.window_session_idx[idx])
        rec = self.sessions[sess_idx]

        emg_mmap = np.load(rec.emg_cache_path, mmap_mode="r")
        pose_mmap = np.load(rec.pose_cache_path, mmap_mode="r")
        valid_mmap = np.load(rec.valid_cache_path, mmap_mode="r")

        label_emg_start = int(self.window_emg_start[idx])
        pose_start = int(self.window_pose_start[idx])

        # Optional time-shift: jitter EMG window start WITHIN the pre-context
        # region (so the 1-s label window is unchanged). This adds effective
        # diversity without misaligning labels.
        if self.augment and self.aug_time_shift_frac > 0 and self.context_before_emg > 0:
            import torch as _t
            max_jit = int(self.context_before_emg * self.aug_time_shift_frac)
            if max_jit > 0:
                jit = int(_t.randint(-max_jit, max_jit + 1, (1,)).item())
                lo = self.context_before_emg
                hi = int(emg_mmap.shape[0]) - self.label_emg_len - self.context_after_emg
                label_emg_start = int(np.clip(label_emg_start + jit, lo, hi))

        emg = self._slice_emg(emg_mmap, label_emg_start)
        if self.augment:
            emg = self._augment_emg(emg)

        pose_label_window = np.asarray(
            pose_mmap[pose_start:pose_start + self.label_pose_len],
            dtype=np.float32,
        ).copy()  # (T_label, 20)
        valid_label = np.asarray(
            valid_mmap[pose_start:pose_start + self.label_pose_len],
            dtype=np.uint8,
        ).copy()  # (T_label,)

        pose_target = self._resample_pose_to_target(pose_label_window)      # (20, T_target)
        pose_valid_target = self._resample_valid_to_target(valid_label)     # (T_target,)

        return {
            "emg": emg,
            "pose_label_window": pose_label_window,                          # (T_label, 20) np
            "pose_target": pose_target,                                      # (20, T_target) torch
            "pose_valid": pose_valid_target,                                 # (T_target,) torch
            "pose_p5": torch.from_numpy(rec.calibration.p5.copy()),          # (20,) torch
            "pose_p95": torch.from_numpy(rec.calibration.p95.copy()),        # (20,) torch
            "session_id": rec.session_id,
            "session_idx": torch.tensor(sess_idx, dtype=torch.long),
            "user_idx": torch.tensor(rec.user_idx, dtype=torch.long),
            "stage_idx": torch.tensor(rec.stage_idx, dtype=torch.long),
            "side_idx": torch.tensor(rec.side_idx, dtype=torch.long),
        }

    # -------------------------------------------------------- sampler helpers

    def session_index_array(self) -> np.ndarray:
        return np.asarray(self.window_session_idx, dtype=np.int64)

    def user_index_array(self) -> np.ndarray:
        sess_idx = self.session_index_array()
        if sess_idx.size == 0:
            return np.zeros((0,), dtype=np.int64)
        per_session = np.asarray([rec.user_idx for rec in self.sessions], dtype=np.int64)
        return per_session[sess_idx]

    def stage_index_array(self) -> np.ndarray:
        sess_idx = self.session_index_array()
        if sess_idx.size == 0:
            return np.zeros((0,), dtype=np.int64)
        per_session = np.asarray([rec.stage_idx for rec in self.sessions], dtype=np.int64)
        return per_session[sess_idx]

    def side_index_array(self) -> np.ndarray:
        sess_idx = self.session_index_array()
        if sess_idx.size == 0:
            return np.zeros((0,), dtype=np.int64)
        per_session = np.asarray([rec.side_idx for rec in self.sessions], dtype=np.int64)
        return per_session[sess_idx]

    def session_calibrations(self) -> List[SessionCalibration]:
        return [rec.calibration for rec in self.sessions]


# ---------------------------------------------------------------------------
# Sequence dataset — clip-level EMG with multiple overlapping intent windows.

class SequenceEMGIntentDataset(EMGIntentDataset):
    """Clip-level dataset for sequence intent training.

    A sample contains one EMG clip plus N consecutive 1-second pose/label
    windows. Evaluation flattens those N windows back to the same robust_v1
    window metric, so sequence training is comparable to the old pipeline.
    """

    def __init__(self, cfg: dict, split: str = "train"):
        self._sequence_index_ready = False
        self.clip_window_indices = np.zeros((0, 0), dtype=np.int64)
        self.clip_session_idx = np.zeros((0,), dtype=np.int64)

        cfg2 = dict(cfg)
        self.clip_sec = float(cfg2.get("clip_sec", 4.0))
        self.subwindow_sec = float(cfg2.get("subwindow_sec", cfg2.get("window_sec", 1.0)))
        self.subwindow_stride_sec = float(cfg2.get("subwindow_stride_sec", cfg2.get("stride_sec", 0.5)))
        cfg2["window_sec"] = self.subwindow_sec
        cfg2["stride_sec"] = self.subwindow_stride_sec
        cfg2["stride_sec_eval"] = self.subwindow_stride_sec
        super().__init__(cfg2, split=split)
        self.cfg = cfg2

        if self.clip_sec + 1e-6 < self.window_sec:
            raise ValueError("clip_sec must be >= window_sec for sequence training")
        self.num_subwindows = int(round((self.clip_sec - self.window_sec) / self.subwindow_stride_sec)) + 1
        self.num_subwindows = max(self.num_subwindows, 1)
        self.clip_emg_len = int(round(self.clip_sec * self.emg_fs))
        self._build_clip_index()
        self._sequence_index_ready = True
        print(
            f"  [{split}] {len(self):,} clips x {self.num_subwindows} windows "
            f"(clip={self.clip_sec:.2f}s/{self.clip_emg_len} samples, "
            f"subwindow={self.window_sec:.2f}s, stride={self.subwindow_stride_sec:.2f}s)"
        )

    def _build_clip_index(self):
        clip_rows: List[np.ndarray] = []
        clip_sessions: List[int] = []
        if self.num_subwindows <= 1:
            for i in range(super().__len__()):
                clip_rows.append(np.asarray([i], dtype=np.int64))
                clip_sessions.append(int(self.window_session_idx[i]))
        else:
            for sess_idx in range(len(self.sessions)):
                win_idx = np.nonzero(self.window_session_idx == sess_idx)[0]
                if win_idx.size < self.num_subwindows:
                    continue
                order = win_idx[np.argsort(self.window_emg_start[win_idx])]
                emg_s = self.window_emg_start[order]
                pose_s = self.window_pose_start[order]
                for j in range(0, order.size - self.num_subwindows + 1):
                    cand = order[j:j + self.num_subwindows]
                    ok_emg = np.all(np.diff(emg_s[j:j + self.num_subwindows]) == self.stride_emg)
                    ok_pose = np.all(np.diff(pose_s[j:j + self.num_subwindows]) == self.stride_pose)
                    if not (ok_emg and ok_pose):
                        continue
                    start = int(self.window_emg_start[cand[0]])
                    rec = self.sessions[sess_idx]
                    if start + self.clip_emg_len > rec.t_emg:
                        continue
                    last_pose = int(self.window_pose_start[cand[-1]])
                    if last_pose + self.label_pose_len > rec.t_pose:
                        continue
                    clip_rows.append(cand.astype(np.int64))
                    clip_sessions.append(sess_idx)
        if clip_rows:
            self.clip_window_indices = np.stack(clip_rows, axis=0).astype(np.int64)
            self.clip_session_idx = np.asarray(clip_sessions, dtype=np.int64)
        else:
            self.clip_window_indices = np.zeros((0, self.num_subwindows), dtype=np.int64)
            self.clip_session_idx = np.zeros((0,), dtype=np.int64)

    def __len__(self) -> int:
        if getattr(self, "_sequence_index_ready", False) and self.clip_window_indices.ndim == 2:
            return int(self.clip_window_indices.shape[0])
        return super().__len__()

    def __getitem__(self, idx: int) -> dict:
        import torch
        win_indices = self.clip_window_indices[int(idx)]
        sess_idx = int(self.window_session_idx[int(win_indices[0])])
        rec = self.sessions[sess_idx]

        emg_mmap = np.load(rec.emg_cache_path, mmap_mode="r")
        pose_mmap = np.load(rec.pose_cache_path, mmap_mode="r")
        valid_mmap = np.load(rec.valid_cache_path, mmap_mode="r")

        clip_start = int(self.window_emg_start[int(win_indices[0])])
        emg_clip = self._slice_emg_span(emg_mmap, clip_start, self.clip_emg_len)
        if self.augment:
            emg_clip = self._augment_emg(emg_clip)

        pose_windows = []
        pose_targets = []
        valid_targets = []
        for wi in win_indices:
            pose_start = int(self.window_pose_start[int(wi)])
            pose_label_window = np.asarray(
                pose_mmap[pose_start:pose_start + self.label_pose_len],
                dtype=np.float32,
            ).copy()
            valid_label = np.asarray(
                valid_mmap[pose_start:pose_start + self.label_pose_len],
                dtype=np.uint8,
            ).copy()
            pose_windows.append(pose_label_window)
            pose_targets.append(self._resample_pose_to_target(pose_label_window))
            valid_targets.append(self._resample_valid_to_target(valid_label))

        return {
            "emg_clip": emg_clip,
            "emg": emg_clip,
            "pose_label_windows": np.stack(pose_windows, axis=0),             # (N, T_label, 20)
            "pose_targets": torch.stack(pose_targets, dim=0),                # (N, 20, T_target)
            "pose_valid": torch.stack(valid_targets, dim=0),                 # (N, T_target)
            "pose_p5": torch.from_numpy(rec.calibration.p5.copy()),          # (20,)
            "pose_p95": torch.from_numpy(rec.calibration.p95.copy()),        # (20,)
            "window_mask": torch.ones(self.num_subwindows, dtype=torch.bool),
            "session_id": rec.session_id,
            "session_idx": torch.tensor(sess_idx, dtype=torch.long),
            "user_idx": torch.tensor(rec.user_idx, dtype=torch.long),
            "stage_idx": torch.tensor(rec.stage_idx, dtype=torch.long),
            "side_idx": torch.tensor(rec.side_idx, dtype=torch.long),
        }

    def session_index_array(self) -> np.ndarray:
        return np.asarray(self.clip_session_idx, dtype=np.int64)


# ---------------------------------------------------------------------------
# Collate — produces normalized pose targets + hard factor refs for eval F1

def _make_collate(
    window_sec: float,
    soft_label_temperatures: Optional[Dict[str, float]] = None,
    thresholds: Optional[Dict[str, float]] = None,
):
    """robust_v1 collate: pose-normalized targets + robust soft CE/state aux.

    The old 18-scalar v7 target is kept as `scalar_targets` for legacy
    diagnostics. The primary continuous target is `intent_state_targets`
    with layout [mean_flex, motion_delta, activity_mag, median_finger(5),
    delta_finger(5)]."""
    import torch
    temperatures = dict(soft_label_temperatures or {})
    label_thresholds = resolve_label_thresholds({"labeler_thresholds": thresholds or {}})

    def collate_fn(batch: List[dict]) -> dict:
        pose_target_stack = torch.stack([b["pose_target"] for b in batch])  # (B, 20, T)
        p5_stack = torch.stack([b["pose_p5"] for b in batch])               # (B, 20)
        p95_stack = torch.stack([b["pose_p95"] for b in batch])             # (B, 20)

        # Normalize pose once using session calibration: pose_normed in [0, 1].
        denom = (p95_stack - p5_stack).clamp(min=1e-3)                       # (B, 20)
        pose_target_normed = (pose_target_stack - p5_stack.unsqueeze(-1)) / denom.unsqueeze(-1)
        pose_target_normed = pose_target_normed.clamp(0.0, 1.0)

        pose_label_batch = pose_target_stack.permute(0, 2, 1).contiguous().numpy()  # (B, T, 20)
        calibrations = [
            SessionCalibration(
                p5=np.asarray(p5_stack[i].numpy(), dtype=np.float32),
                p95=np.asarray(p95_stack[i].numpy(), dtype=np.float32),
            )
            for i in range(len(batch))
        ]
        robust_factors = derive_factors_batch(
            pose_label_batch,
            calibrations,
            window_sec=window_sec,
            thresholds=label_thresholds,
        )
        primitive_targets = compute_primitive_targets_batch(
            pose_label_batch,
            calibrations,
            thresholds=label_thresholds,
        )
        intent_state_v3 = compute_hier_state_batch(
            pose_label_batch,
            calibrations,
            thresholds=label_thresholds,
        )
        factors = decode_hierarchical_factors(intent_state_v3, thresholds=label_thresholds)
        intent_state = hier_state_to_intent_state(intent_state_v3)
        primitive_factors = decode_factors_from_primitives(primitive_targets, thresholds=label_thresholds)
        direction_label, direction_mask = direction_from_hier_state(intent_state_v3, thresholds=label_thresholds)
        scalars = compute_window_scalars_batch(pose_label_batch, calibrations, window_sec=window_sec)
        soft = hierarchical_soft_labels_batch(intent_state_v3, thresholds=label_thresholds, temperatures=temperatures)
        primitive_soft = primitive_soft_labels_batch(primitive_targets, thresholds=label_thresholds, temperatures=temperatures)

        finger_targets = torch.stack([
            pose_target_normed[:, DEFAULT_JOINT_SCHEMA_20[finger], :].mean(dim=1)
            for finger in FINGER_ORDER
        ], dim=1)

        finger_np = finger_targets.permute(0, 2, 1).contiguous().numpy()
        legacy = legacy_labeler_from_finger_trajectory_batch(
            finger_np,
            window_sec=window_sec,
            thresholds=label_thresholds,
        )
        legacy_soft = soft_labels_batch(scalars, thresholds=label_thresholds, temperatures=temperatures)

        return {
            "emg": torch.stack([b["emg"] for b in batch]),
            "pose_p5": p5_stack,
            "pose_p95": p95_stack,
            "pose_target": pose_target_stack.float(),
            "pose_target_normed": pose_target_normed.float(),
            "finger_target_normed": finger_targets.float(),
            "intent_state_v3": torch.from_numpy(intent_state_v3).float(),
            "hier_intent_targets": torch.from_numpy(intent_state_v3).float(),
            "primitive_targets": torch.from_numpy(primitive_targets).float(),
            "intent_state_targets": torch.from_numpy(intent_state).float(),
            "scalar_targets": torch.from_numpy(scalars).float(),
            "direction_label": torch.from_numpy(direction_label).long(),
            "direction_mask": torch.from_numpy(direction_mask).bool(),
            "handshape_label": torch.from_numpy(factors["HANDSHAPE"]).long(),
            "fingers_label": torch.from_numpy(factors["FINGERS"]).long(),
            "motion_label": torch.from_numpy(factors["MOTION"]).long(),
            "activity_label": torch.from_numpy(factors["ACTIVITY"]).long(),
            "primitive_handshape_label": torch.from_numpy(primitive_factors["HANDSHAPE"]).long(),
            "primitive_fingers_label": torch.from_numpy(primitive_factors["FINGERS"]).long(),
            "primitive_motion_label": torch.from_numpy(primitive_factors["MOTION"]).long(),
            "primitive_activity_label": torch.from_numpy(primitive_factors["ACTIVITY"]).long(),
            "robust_handshape_label": torch.from_numpy(robust_factors["HANDSHAPE"]).long(),
            "robust_fingers_label": torch.from_numpy(robust_factors["FINGERS"]).long(),
            "robust_motion_label": torch.from_numpy(robust_factors["MOTION"]).long(),
            "robust_activity_label": torch.from_numpy(robust_factors["ACTIVITY"]).long(),
            "speed_label": torch.from_numpy(legacy["SPEED"]).long(),
            "legacy_handshape_label": torch.from_numpy(legacy["HANDSHAPE"]).long(),
            "legacy_fingers_label": torch.from_numpy(legacy["FINGERS"]).long(),
            "legacy_motion_label": torch.from_numpy(legacy["MOTION"]).long(),
            "legacy_speed_label": torch.from_numpy(legacy["SPEED"]).long(),
            "handshape_soft": torch.from_numpy(soft["HANDSHAPE"]).float(),
            "fingers_soft": torch.from_numpy(soft["FINGERS"]).float(),
            "motion_soft": torch.from_numpy(soft["MOTION"]).float(),
            "activity_soft": torch.from_numpy(soft["ACTIVITY"]).float(),
            "primitive_handshape_soft": torch.from_numpy(primitive_soft["HANDSHAPE"]).float(),
            "primitive_fingers_soft": torch.from_numpy(primitive_soft["FINGERS"]).float(),
            "primitive_motion_soft": torch.from_numpy(primitive_soft["MOTION"]).float(),
            "primitive_activity_soft": torch.from_numpy(primitive_soft["ACTIVITY"]).float(),
            "legacy_speed_soft": torch.from_numpy(legacy_soft["SPEED"]).float(),
            "session_id": [b["session_id"] for b in batch],
            "session_idx": torch.stack([b["session_idx"] for b in batch]),
            "user_idx": torch.stack([b["user_idx"] for b in batch]),
            "stage_idx": torch.stack([b["stage_idx"] for b in batch]),
            "side_idx": torch.stack([b["side_idx"] for b in batch]),
        }

    return collate_fn


collate_fn = _make_collate(1.0)


def _make_sequence_collate(
    window_sec: float,
    soft_label_temperatures: Optional[Dict[str, float]] = None,
    thresholds: Optional[Dict[str, float]] = None,
):
    """Sequence collate with shape (B, N, ...), labels derived per subwindow."""
    import torch
    temperatures = dict(soft_label_temperatures or {})
    label_thresholds = resolve_label_thresholds({"labeler_thresholds": thresholds or {}})

    def collate_fn(batch: List[dict]) -> dict:
        pose_target_stack = torch.stack([b["pose_targets"] for b in batch])  # (B, N, 20, T)
        p5_stack = torch.stack([b["pose_p5"] for b in batch])                # (B, 20)
        p95_stack = torch.stack([b["pose_p95"] for b in batch])              # (B, 20)
        B, N, J, T = pose_target_stack.shape

        denom = (p95_stack - p5_stack).clamp(min=1e-3)
        pose_target_normed = (
            pose_target_stack - p5_stack[:, None, :, None]
        ) / denom[:, None, :, None]
        pose_target_normed = pose_target_normed.clamp(0.0, 1.0)

        pose_flat = pose_target_stack.reshape(B * N, J, T).permute(0, 2, 1).contiguous().numpy()
        calibrations = []
        for i in range(B):
            cal = SessionCalibration(
                p5=np.asarray(p5_stack[i].numpy(), dtype=np.float32),
                p95=np.asarray(p95_stack[i].numpy(), dtype=np.float32),
            )
            calibrations.extend([cal] * N)
        robust_factors = derive_factors_batch(
            pose_flat,
            calibrations,
            window_sec=window_sec,
            thresholds=label_thresholds,
        )
        primitive_targets = compute_primitive_targets_batch(
            pose_flat,
            calibrations,
            thresholds=label_thresholds,
        )
        intent_state_v3 = compute_hier_state_batch(
            pose_flat,
            calibrations,
            thresholds=label_thresholds,
        )
        factors = decode_hierarchical_factors(intent_state_v3, thresholds=label_thresholds)
        intent_state = hier_state_to_intent_state(intent_state_v3)
        primitive_factors = decode_factors_from_primitives(primitive_targets, thresholds=label_thresholds)
        direction_label, direction_mask = direction_from_hier_state(intent_state_v3, thresholds=label_thresholds)
        scalars = compute_window_scalars_batch(pose_flat, calibrations, window_sec=window_sec)
        soft = hierarchical_soft_labels_batch(intent_state_v3, thresholds=label_thresholds, temperatures=temperatures)
        primitive_soft = primitive_soft_labels_batch(primitive_targets, thresholds=label_thresholds, temperatures=temperatures)

        finger_targets = torch.stack([
            pose_target_normed[:, :, DEFAULT_JOINT_SCHEMA_20[finger], :].mean(dim=2)
            for finger in FINGER_ORDER
        ], dim=2)  # (B, N, 5, T)
        finger_flat = finger_targets.reshape(B * N, len(FINGER_ORDER), T).permute(0, 2, 1).contiguous().numpy()
        legacy = legacy_labeler_from_finger_trajectory_batch(
            finger_flat,
            window_sec=window_sec,
            thresholds=label_thresholds,
        )
        legacy_soft = soft_labels_batch(scalars, thresholds=label_thresholds, temperatures=temperatures)

        def _lab(name: str) -> torch.Tensor:
            return torch.from_numpy(factors[name].reshape(B, N)).long()

        def _legacy_lab(name: str) -> torch.Tensor:
            return torch.from_numpy(legacy[name].reshape(B, N)).long()

        def _soft(name: str) -> torch.Tensor:
            return torch.from_numpy(soft[name].reshape(B, N, -1)).float()

        def _primitive_lab(name: str) -> torch.Tensor:
            return torch.from_numpy(primitive_factors[name].reshape(B, N)).long()

        def _primitive_soft(name: str) -> torch.Tensor:
            return torch.from_numpy(primitive_soft[name].reshape(B, N, -1)).float()

        return {
            "emg_clip": torch.stack([b["emg_clip"] for b in batch]),
            "emg": torch.stack([b["emg"] for b in batch]),
            "window_mask": torch.stack([b["window_mask"] for b in batch]),
            "pose_p5": p5_stack,
            "pose_p95": p95_stack,
            "pose_target": pose_target_stack.float(),
            "pose_target_normed": pose_target_normed.float(),
            "finger_target_normed": finger_targets.float(),
            "intent_state_v3": torch.from_numpy(intent_state_v3.reshape(B, N, -1)).float(),
            "hier_intent_targets": torch.from_numpy(intent_state_v3.reshape(B, N, -1)).float(),
            "primitive_targets": torch.from_numpy(primitive_targets.reshape(B, N, -1)).float(),
            "intent_state_targets": torch.from_numpy(intent_state.reshape(B, N, -1)).float(),
            "scalar_targets": torch.from_numpy(scalars.reshape(B, N, -1)).float(),
            "direction_label": torch.from_numpy(direction_label.reshape(B, N)).long(),
            "direction_mask": torch.from_numpy(direction_mask.reshape(B, N)).bool(),
            "handshape_label": _lab("HANDSHAPE"),
            "fingers_label": _lab("FINGERS"),
            "motion_label": _lab("MOTION"),
            "activity_label": _lab("ACTIVITY"),
            "primitive_handshape_label": _primitive_lab("HANDSHAPE"),
            "primitive_fingers_label": _primitive_lab("FINGERS"),
            "primitive_motion_label": _primitive_lab("MOTION"),
            "primitive_activity_label": _primitive_lab("ACTIVITY"),
            "robust_handshape_label": torch.from_numpy(robust_factors["HANDSHAPE"].reshape(B, N)).long(),
            "robust_fingers_label": torch.from_numpy(robust_factors["FINGERS"].reshape(B, N)).long(),
            "robust_motion_label": torch.from_numpy(robust_factors["MOTION"].reshape(B, N)).long(),
            "robust_activity_label": torch.from_numpy(robust_factors["ACTIVITY"].reshape(B, N)).long(),
            "speed_label": _legacy_lab("SPEED"),
            "legacy_handshape_label": _legacy_lab("HANDSHAPE"),
            "legacy_fingers_label": _legacy_lab("FINGERS"),
            "legacy_motion_label": _legacy_lab("MOTION"),
            "legacy_speed_label": _legacy_lab("SPEED"),
            "handshape_soft": _soft("HANDSHAPE"),
            "fingers_soft": _soft("FINGERS"),
            "motion_soft": _soft("MOTION"),
            "activity_soft": _soft("ACTIVITY"),
            "primitive_handshape_soft": _primitive_soft("HANDSHAPE"),
            "primitive_fingers_soft": _primitive_soft("FINGERS"),
            "primitive_motion_soft": _primitive_soft("MOTION"),
            "primitive_activity_soft": _primitive_soft("ACTIVITY"),
            "legacy_speed_soft": torch.from_numpy(legacy_soft["SPEED"].reshape(B, N, -1)).float(),
            "session_id": [b["session_id"] for b in batch],
            "session_idx": torch.stack([b["session_idx"] for b in batch]),
            "user_idx": torch.stack([b["user_idx"] for b in batch]),
            "stage_idx": torch.stack([b["stage_idx"] for b in batch]),
            "side_idx": torch.stack([b["side_idx"] for b in batch]),
        }

    return collate_fn


# ---------------------------------------------------------------------------
# Samplers — default is uniform/distributed. Session-balanced is opt-in.

def _normalize_and_clip(weights: np.ndarray, clip_range: Tuple[float, float]) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return w.astype(np.float32)
    w = np.maximum(w, 1e-8)
    w = w / max(float(w.mean()), 1e-8)
    lo, hi = clip_range
    w = np.clip(w, lo, hi)
    w = w / max(float(w.mean()), 1e-8)
    return w.astype(np.float32)


class WeightedDistributedSampler:
    """Multinomial-with-replacement distributed sampler."""

    def __init__(self, dataset: EMGIntentDataset, weights: np.ndarray, rank: int = 0, world_size: int = 1, seed: int = 42):
        import torch
        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = max(int(world_size), 1)
        self.seed = int(seed)
        self.epoch = 0
        weights = np.asarray(weights, dtype=np.float32)
        if weights.shape[0] != len(dataset):
            raise ValueError(f"Sampler weights length mismatch: {weights.shape[0]} vs {len(dataset)}")
        self.weights = torch.tensor(weights, dtype=torch.float32)
        self.num_samples = int(math.ceil(len(dataset) / self.world_size)) if len(dataset) else 0
        self.total_size = self.num_samples * self.world_size

    def __iter__(self):
        import torch
        if len(self.dataset) == 0:
            return iter([])
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        rank_indices = indices[self.rank:self.total_size:self.world_size]
        return iter(rank_indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)


class SessionBalancedSampler(WeightedDistributedSampler):
    """Weight each window by inverse session frequency (sqrt-smoothed)."""

    def __init__(self, dataset: EMGIntentDataset, rank: int = 0, world_size: int = 1, seed: int = 42):
        sess_idx = dataset.session_index_array()
        if sess_idx.size == 0:
            weights = np.zeros((0,), dtype=np.float32)
        else:
            counts = np.bincount(sess_idx)
            per_window = 1.0 / np.sqrt(np.maximum(counts[sess_idx], 1))
            weights = _normalize_and_clip(per_window, dataset.sampler_weight_clip)
        super().__init__(dataset, weights, rank=rank, world_size=world_size, seed=seed)


class DomainBalancedSampler(WeightedDistributedSampler):
    """Balance train windows across session, user, stage, and optionally side.

    The held-out metrics are dominated by user/stage generalization. Uniform
    window sampling over-represents long/common train recordings, so this
    sampler uses the geometric mean of inverse-sqrt group frequencies. The
    result is gentler than strict inverse weighting, but it keeps rare
    users/stages in the gradient stream every epoch.
    """

    GROUP_GETTERS = {
        "session": lambda dataset: dataset.session_index_array(),
        "user": lambda dataset: dataset.user_index_array(),
        "stage": lambda dataset: dataset.stage_index_array(),
        "side": lambda dataset: dataset.side_index_array(),
    }

    def __init__(
        self,
        dataset: EMGIntentDataset,
        groups: Optional[Sequence[str]] = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ):
        if len(dataset) == 0:
            weights = np.zeros((0,), dtype=np.float32)
        else:
            group_names = [str(g).lower() for g in (groups or ("session", "user", "stage"))]
            parts = []
            for name in group_names:
                getter = self.GROUP_GETTERS.get(name)
                if getter is None:
                    raise ValueError(
                        f"Unknown sampler balance group '{name}'. "
                        f"Expected one of {sorted(self.GROUP_GETTERS)}"
                    )
                ids = np.asarray(getter(dataset), dtype=np.int64)
                if ids.shape[0] != len(dataset):
                    raise ValueError(f"Group '{name}' produced {ids.shape[0]} ids for {len(dataset)} windows")
                ids = ids - int(ids.min()) if ids.size else ids
                counts = np.bincount(ids)
                parts.append(1.0 / np.sqrt(np.maximum(counts[ids], 1)))
            per_window = np.prod(parts, axis=0) ** (1.0 / max(len(parts), 1))
            weights = _normalize_and_clip(per_window, dataset.sampler_weight_clip)
        super().__init__(dataset, weights, rank=rank, world_size=world_size, seed=seed)


# ---------------------------------------------------------------------------
# DataLoader factory

def get_dataloader(
    cfg: dict,
    split: str,
    batch_size: int,
    num_workers: int = 0,
    rank: int = 0,
    world_size: int = 1,
):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    window_sec = float(cfg.get("window_sec", 1.0))
    clip_sec = float(cfg.get("clip_sec", window_sec))
    sequence_training = bool(cfg.get("sequence_training", False)) or clip_sec > window_sec + 1e-6
    ds = SequenceEMGIntentDataset(cfg=cfg, split=split) if sequence_training else EMGIntentDataset(cfg=cfg, split=split)
    soft_temperatures = dict(cfg.get("soft_label_temperatures", {}) or {})
    label_thresholds = resolve_label_thresholds(cfg)
    if sequence_training:
        collate = _make_sequence_collate(
            ds.window_sec,
            soft_label_temperatures=soft_temperatures,
            thresholds=label_thresholds,
        )
    else:
        collate = _make_collate(
            ds.window_sec,
            soft_label_temperatures=soft_temperatures,
            thresholds=label_thresholds,
        )

    sampler = None
    shuffle = split == "train"
    sampler_mode = str(cfg.get("sampler_mode", "uniform")).lower()
    seed = int(cfg.get("seed", 42))

    if split == "train":
        if sampler_mode == "session_balanced" or ds.session_balanced_sampling:
            sampler = SessionBalancedSampler(ds, rank=rank, world_size=world_size, seed=seed)
            shuffle = False
        elif sampler_mode in {"domain_balanced", "user_stage_balanced", "session_user_stage_balanced"}:
            groups = cfg.get("sampler_balance_groups", ["session", "user", "stage"])
            sampler = DomainBalancedSampler(ds, groups=groups, rank=rank, world_size=world_size, seed=seed)
            shuffle = False
        elif world_size > 1:
            sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=seed)
            shuffle = False
    else:
        if world_size > 1:
            sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False, seed=seed)
            shuffle = False

    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train"),
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(ds, **loader_kwargs)
    loader.dataset_ref = ds  # handy for trainer access
    loader.sampler_ref = sampler
    return loader, sampler


__all__ = [
    "EMG_FS",
    "POSE_FS",
    "EMGIntentDataset",
    "SequenceEMGIntentDataset",
    "DomainBalancedSampler",
    "SessionBalancedSampler",
    "WeightedDistributedSampler",
    "collate_fn",
    "get_dataloader",
]
