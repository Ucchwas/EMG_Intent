"""Session-normalized, deterministic robust_v1 labeler for EMG intent learning.

robust_v1 taxonomy (see data/vocab.py). The primary paper-facing factors are
HANDSHAPE, FINGERS, MOTION, and ACTIVITY. Legacy v7 SPEED is still decoded for
diagnostics, but it is no longer a checkpoint-selection target.

  * **Pure function of pose.** No EMG, no RNG, no learned parameters.
  * **Session-normalized.** Per-joint (p5, p95) percentiles normalize pose to
    [0, 1] per session; fixed thresholds live in `LABEL_THRESHOLDS` and
    operate on that normalized space.
  * **Robust endpoint dynamics.** MOTION and ACTIVITY use medians over the
    first/last 20% of the normalized finger-flexion window. That replaces
    brittle instantaneous SPEED derivatives with endpoint change features
    that survive realistic pose noise.
  * **Same function, both sides.** The labeler runs on GT pose at training
    time and on predicted pose/finger trajectories at evaluation time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from data.vocab import FACTOR2IDX, IDX2FACTOR, LEGACY_PROGRAM_KEYS, PROGRAM_KEYS, VOCAB

# ---------------------------------------------------------------------------
# Versioning

LABELER_VERSION = "robust-v1-pose-grounded-2026-04-26"

# ---------------------------------------------------------------------------
# Joint schema: emg2pose exposes a 20-D joint angle vector. Each finger has 4
# joints (CMC/MCP/PIP/DIP). Aggregate per-finger flexion = mean across the 4.

FINGER_ORDER: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

DEFAULT_JOINT_SCHEMA_20: Dict[str, List[int]] = {
    "thumb":  [0, 1, 2, 3],
    "index":  [4, 5, 6, 7],
    "middle": [8, 9, 10, 11],
    "ring":   [12, 13, 14, 15],
    "little": [16, 17, 18, 19],
}
NUM_JOINTS: int = 20
NUM_FINGERS: int = 5

# robust_v1 continuous state layout. This is the primary regression target:
# [mean_flex, motion_delta, activity_mag, median_finger(5), delta_finger(5)].
NUM_INTENT_STATE_TARGETS: int = 13
INTENT_INDEX_MEAN_FLEX: int = 0
INTENT_INDEX_MOTION_DELTA: int = 1
INTENT_INDEX_ACTIVITY_MAG: int = 2
INTENT_SLICE_MEDIAN_FINGER: slice = slice(3, 8)
INTENT_SLICE_DELTA_FINGER: slice = slice(8, 13)

# ---------------------------------------------------------------------------
# Fixed thresholds on session-normalized pose. All values are in the
# normalized [0, 1] space (0 = user's p5 pose, 1 = p95 pose).

LABEL_THRESHOLDS = {
    # HANDSHAPE (3 classes): priority open → grasp → flat.
    "hs_open_mean_flex_max":      0.32,   # mean finger flex < this → open
    "hs_grasp_min_flex_min":      0.40,   # min(all fingers) > this AND
    "hs_grasp_mean_flex_min":     0.50,   # mean(all fingers) > this → grasp

    # FINGERS (2 classes): "all" = uniformly flexed, "partial" = everything
    # else (including extended / asymmetric / transition).
    "fg_all_mean_min":            0.40,   # mean finger flex > this AND
    "fg_all_std_max":             0.12,   # per-finger spread < this → all

    # MOTION (3 classes): dead zone for hold; sign decides flex/extend.
    # Gap width 0.08 (was 0.01 in v3) — above per-window labeler noise floor.
    "mo_hold_abs_vel_max":        0.08,   # |mean velocity| < this → hold

    # SPEED (2 classes): single threshold at the empirical median of |dv/dt|.
    "sp_slow_max":                0.15,   # mean |dflex/dt| < this → slow

    # robust_v1 endpoint-change labels.
    "motion_delta_hold_max":       0.0356, # |late - early mean flex| < this → hold
    "activity_move_min":           0.0837, # mean |late - early per finger| >= this → moving
    "endpoint_frac":               0.20,   # first/last fraction used for robust endpoints
}


def resolve_label_thresholds(cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """Return label thresholds with optional config overrides applied.

    Accepted shapes:
      * full config: {"labeler": {"thresholds": {...}}}
      * data-only config: {"labeler_thresholds": {...}}
      * direct mapping: {"thresholds": {...}}
    Unknown keys raise, so train/eval cannot silently drift on misspelled
    threshold names.
    """
    out = {k: float(v) for k, v in LABEL_THRESHOLDS.items()}
    if not cfg:
        return out

    overrides: Mapping[str, Any] = {}
    if "labeler" in cfg and isinstance(cfg.get("labeler"), Mapping):
        maybe = cfg["labeler"].get("thresholds", {})
        if isinstance(maybe, Mapping):
            overrides = maybe
    elif "labeler_thresholds" in cfg and isinstance(cfg.get("labeler_thresholds"), Mapping):
        overrides = cfg["labeler_thresholds"]
    elif "thresholds" in cfg and isinstance(cfg.get("thresholds"), Mapping):
        overrides = cfg["thresholds"]

    unknown = sorted(set(overrides) - set(LABEL_THRESHOLDS))
    if unknown:
        raise ValueError(f"Unknown label threshold key(s): {unknown}")
    for key, value in overrides.items():
        out[key] = float(value)
    return out

# Default calibration to use when a session has no stored (p5, p95). The
# mean of trained sessions on emg2pose lands in roughly (-0.1, 1.3) rad.
DEFAULT_POSE_P5 = -0.1
DEFAULT_POSE_P95 = 1.3


# ---------------------------------------------------------------------------
# Session calibration

@dataclass(frozen=True)
class SessionCalibration:
    """Per-session (p5, p95) normalization. Arrays are shape (20,)."""
    p5: np.ndarray   # (20,) float32
    p95: np.ndarray  # (20,) float32

    def denom(self) -> np.ndarray:
        return np.maximum(self.p95 - self.p5, 1e-3).astype(np.float32)

    def to_dict(self) -> Dict[str, List[float]]:
        return {"p5": self.p5.astype(float).tolist(), "p95": self.p95.astype(float).tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, List[float]]) -> "SessionCalibration":
        p5 = np.asarray(d.get("p5", [DEFAULT_POSE_P5] * NUM_JOINTS), dtype=np.float32)
        p95 = np.asarray(d.get("p95", [DEFAULT_POSE_P95] * NUM_JOINTS), dtype=np.float32)
        return cls(p5=p5, p95=p95)

    @classmethod
    def default(cls) -> "SessionCalibration":
        return cls(
            p5=np.full(NUM_JOINTS, DEFAULT_POSE_P5, dtype=np.float32),
            p95=np.full(NUM_JOINTS, DEFAULT_POSE_P95, dtype=np.float32),
        )


def compute_session_calibration(
    pose: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    p_low: float = 5.0,
    p_high: float = 95.0,
) -> SessionCalibration:
    """Compute (p5, p95) per joint from a full-session pose array."""
    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != NUM_JOINTS:
        raise ValueError(f"Expected pose shape (T, {NUM_JOINTS}), got {pose.shape}")

    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if valid_mask.shape[0] != pose.shape[0]:
            raise ValueError(f"valid_mask length {valid_mask.shape[0]} != pose length {pose.shape[0]}")
        pose = pose[valid_mask]

    if pose.shape[0] < 8:
        return SessionCalibration.default()

    p5 = np.percentile(pose, p_low, axis=0).astype(np.float32)
    p95 = np.percentile(pose, p_high, axis=0).astype(np.float32)
    return SessionCalibration(p5=p5, p95=p95)


# ---------------------------------------------------------------------------
# Normalization + per-finger aggregation

def normalize_pose(pose: np.ndarray, calibration: SessionCalibration) -> np.ndarray:
    """Normalize pose to [0, 1] per joint using session calibration."""
    pose = np.asarray(pose, dtype=np.float32)
    denom = calibration.denom()
    normed = (pose - calibration.p5[None, :]) / denom[None, :]
    np.clip(normed, 0.0, 1.0, out=normed)
    return normed


def per_finger_flexion(pose_normed: np.ndarray) -> np.ndarray:
    """Aggregate per-finger flexion by averaging the 4 joints of each finger."""
    T = pose_normed.shape[0]
    out = np.empty((T, NUM_FINGERS), dtype=np.float32)
    for fi, finger in enumerate(FINGER_ORDER):
        joint_ids = DEFAULT_JOINT_SCHEMA_20[finger]
        out[:, fi] = pose_normed[:, joint_ids].mean(axis=1)
    return out


# ---------------------------------------------------------------------------
# derive_factors — the core labeler

@dataclass(frozen=True)
class WindowFactors:
    """Integer class indices for a single pose window."""
    handshape: int
    fingers: int
    motion: int
    activity: int
    # Legacy v7 SPEED remains attached for diagnostics, but is not part of
    # the robust_v1 primary program.
    speed: int = -1

    def to_program_string(self) -> str:
        return (
            f"HANDSHAPE={IDX2FACTOR['HANDSHAPE'][self.handshape]}; "
            f"FINGERS={IDX2FACTOR['FINGERS'][self.fingers]}; "
            f"MOTION={IDX2FACTOR['MOTION'][self.motion]}; "
            f"ACTIVITY={IDX2FACTOR['ACTIVITY'][self.activity]}"
        )

    def to_legacy_program_string(self) -> str:
        return (
            f"HANDSHAPE={IDX2FACTOR['HANDSHAPE'][self.handshape]}; "
            f"FINGERS={IDX2FACTOR['FINGERS'][self.fingers]}; "
            f"MOTION={IDX2FACTOR['MOTION'][self.motion]}; "
            f"SPEED={IDX2FACTOR['SPEED'][self.speed]}"
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "HANDSHAPE": self.handshape,
            "FINGERS": self.fingers,
            "MOTION": self.motion,
            "ACTIVITY": self.activity,
            "SPEED": self.speed,
        }


def _classify_handshape(median_finger_flex: np.ndarray, thr: dict) -> int:
    """Window-median per-finger flexion (shape 5,) → HANDSHAPE index.

    Priority: open → grasp → flat.
    """
    mean_flex = float(median_finger_flex.mean())
    min_flex = float(median_finger_flex.min())

    if mean_flex < thr["hs_open_mean_flex_max"]:
        return FACTOR2IDX["HANDSHAPE"]["open"]
    if min_flex > thr["hs_grasp_min_flex_min"] and mean_flex > thr["hs_grasp_mean_flex_min"]:
        return FACTOR2IDX["HANDSHAPE"]["grasp"]
    return FACTOR2IDX["HANDSHAPE"]["flat"]


def _classify_fingers(median_finger_flex: np.ndarray, thr: dict) -> int:
    """Window-median per-finger flexion → FINGERS (all | partial).

    "all" = uniformly flexed hand (high mean, low spread); "partial" = everything
    else (extended, asymmetric, transitional).
    """
    mean_flex = float(median_finger_flex.mean())
    std_flex = float(median_finger_flex.std())
    if mean_flex > thr["fg_all_mean_min"] and std_flex < thr["fg_all_std_max"]:
        return FACTOR2IDX["FINGERS"]["all"]
    return FACTOR2IDX["FINGERS"]["partial"]


def _compute_window_scalars(
    finger_flex: np.ndarray,
    window_sec: float,
) -> Tuple[float, float]:
    """Return (signed_slope, mean_abs_speed) of mean-flexion trajectory.

    Signed slope: least-squares fit (flex / sec). Mean abs speed: mean of
    per-frame |dflex/dt|. Both in normalized-flex units / second.
    """
    mean_traj = finger_flex.mean(axis=1).astype(np.float32)  # (T,)
    T = mean_traj.shape[0]
    if T < 2:
        return 0.0, 0.0
    fs = float(T) / max(float(window_sec), 1e-3)
    t_sec = np.arange(T, dtype=np.float32) / fs
    dt = t_sec - t_sec.mean()
    dy = mean_traj - mean_traj.mean()
    denom = float((dt * dt).sum())
    slope = float((dt * dy).sum() / denom) if denom > 1e-9 else 0.0
    mean_abs_speed = float(np.abs(np.diff(mean_traj) * fs).mean())
    return slope, mean_abs_speed


def _endpoint_finger_features(
    finger_flex: np.ndarray,
    endpoint_frac: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Robust endpoint features from normalized finger flexion.

    Uses medians over the first and last window fractions, so a few noisy
    frames cannot flip the label. Returns early/late endpoint vectors,
    per-finger delta, median posture, mean signed delta, activity magnitude,
    and mean flexion.
    """
    finger = np.asarray(finger_flex, dtype=np.float32)
    if finger.ndim != 2 or finger.shape[1] != NUM_FINGERS:
        raise ValueError(f"Expected finger_flex shape (T, {NUM_FINGERS}), got {finger.shape}")
    T = int(finger.shape[0])
    k = max(3, int(round(T * max(float(endpoint_frac), 1e-3))))
    k = min(k, T)
    early = np.median(finger[:k], axis=0).astype(np.float32)
    late = np.median(finger[-k:], axis=0).astype(np.float32)
    delta = (late - early).astype(np.float32)
    median_finger = np.median(finger, axis=0).astype(np.float32)
    motion_delta = float(delta.mean())
    activity_mag = float(np.abs(delta).mean())
    mean_flex = float(finger.mean())
    return early, late, delta, median_finger, motion_delta, activity_mag, mean_flex


def _classify_motion(slope: float, thr: dict) -> int:
    """MOTION (extend | flex | hold). Dead zone for hold, sign picks flex/extend."""
    if abs(slope) < thr["mo_hold_abs_vel_max"]:
        return FACTOR2IDX["MOTION"]["hold"]
    if slope > 0.0:
        return FACTOR2IDX["MOTION"]["flex"]
    return FACTOR2IDX["MOTION"]["extend"]


def _classify_speed(mean_abs_speed: float, thr: dict) -> int:
    """SPEED (slow | fast). Single threshold on |dflex/dt|."""
    if mean_abs_speed < thr["sp_slow_max"]:
        return FACTOR2IDX["SPEED"]["slow"]
    return FACTOR2IDX["SPEED"]["fast"]


def _classify_motion_delta(motion_delta: float, thr: dict) -> int:
    """robust_v1 MOTION from endpoint mean-flex delta."""
    dead = float(thr["motion_delta_hold_max"])
    if abs(float(motion_delta)) < dead:
        return FACTOR2IDX["MOTION"]["hold"]
    if motion_delta > 0.0:
        return FACTOR2IDX["MOTION"]["flex"]
    return FACTOR2IDX["MOTION"]["extend"]


def _classify_activity(activity_mag: float, thr: dict) -> int:
    """robust_v1 ACTIVITY from endpoint absolute per-finger change."""
    if float(activity_mag) < float(thr["activity_move_min"]):
        return FACTOR2IDX["ACTIVITY"]["stable"]
    return FACTOR2IDX["ACTIVITY"]["moving"]


def compute_intent_state_from_finger_trajectory(
    finger_flex: np.ndarray,
    thresholds: Optional[dict] = None,
) -> np.ndarray:
    """Return robust_v1 13-D continuous intent state from (T, 5) flexion."""
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    finger = np.asarray(finger_flex, dtype=np.float32)
    finger = np.clip(finger, 0.0, 1.0)
    _, _, delta, median_finger, motion_delta, activity_mag, mean_flex = _endpoint_finger_features(
        finger,
        endpoint_frac=float(thr.get("endpoint_frac", 0.20)),
    )
    out = np.empty(NUM_INTENT_STATE_TARGETS, dtype=np.float32)
    out[INTENT_INDEX_MEAN_FLEX] = mean_flex
    out[INTENT_INDEX_MOTION_DELTA] = motion_delta
    out[INTENT_INDEX_ACTIVITY_MAG] = activity_mag
    out[INTENT_SLICE_MEDIAN_FINGER] = median_finger
    out[INTENT_SLICE_DELTA_FINGER] = delta
    return out


def compute_intent_state(
    pose_window_normed: np.ndarray,
    thresholds: Optional[dict] = None,
) -> np.ndarray:
    """Return robust_v1 13-D state from one normalized pose window."""
    pose = np.asarray(pose_window_normed, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != NUM_JOINTS:
        raise ValueError(f"Expected pose shape (T, {NUM_JOINTS}), got {pose.shape}")
    pose = np.clip(pose, 0.0, 1.0)
    return compute_intent_state_from_finger_trajectory(
        per_finger_flexion(pose),
        thresholds=thresholds,
    )


def compute_intent_state_batch(
    pose_batch: np.ndarray,
    calibrations: Sequence[SessionCalibration],
    thresholds: Optional[dict] = None,
) -> np.ndarray:
    """Batched robust_v1 state extraction from raw pose windows."""
    pose_batch = np.asarray(pose_batch, dtype=np.float32)
    B = pose_batch.shape[0]
    if B != len(calibrations):
        raise ValueError(f"Batch size {B} != num calibrations {len(calibrations)}")
    out = np.empty((B, NUM_INTENT_STATE_TARGETS), dtype=np.float32)
    for i in range(B):
        normed = normalize_pose(pose_batch[i], calibrations[i])
        out[i] = compute_intent_state(normed, thresholds=thresholds)
    return out


def factors_from_intent_state(
    intent_state: np.ndarray,
    thresholds: Optional[dict] = None,
) -> WindowFactors:
    """Decode robust_v1 factors from a 13-D intent state vector."""
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    s = np.asarray(intent_state, dtype=np.float32).reshape(-1)
    if s.shape[0] != NUM_INTENT_STATE_TARGETS:
        raise ValueError(
            f"Expected intent_state of length {NUM_INTENT_STATE_TARGETS}, got {s.shape[0]}"
        )
    median_finger = s[INTENT_SLICE_MEDIAN_FINGER]
    motion_delta = float(s[INTENT_INDEX_MOTION_DELTA])
    activity_mag = float(s[INTENT_INDEX_ACTIVITY_MAG])
    return WindowFactors(
        handshape=_classify_handshape(median_finger, thr),
        fingers=_classify_fingers(median_finger, thr),
        motion=_classify_motion_delta(motion_delta, thr),
        activity=_classify_activity(activity_mag, thr),
        speed=-1,
    )


def labeler_from_intent_state_batch(
    intent_state: np.ndarray,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Decode primary robust_v1 factors from a (B, 13) state batch."""
    s = np.asarray(intent_state, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != NUM_INTENT_STATE_TARGETS:
        raise ValueError(f"Expected intent_state shape (B, {NUM_INTENT_STATE_TARGETS}), got {s.shape}")
    B = s.shape[0]
    out = {key: np.empty(B, dtype=np.int64) for key in PROGRAM_KEYS}
    for i in range(B):
        f = factors_from_intent_state(s[i], thresholds=thresholds)
        out["HANDSHAPE"][i] = f.handshape
        out["FINGERS"][i] = f.fingers
        out["MOTION"][i] = f.motion
        out["ACTIVITY"][i] = f.activity
    return out


def _factors_from_normed(
    pose_normed: np.ndarray,
    window_sec: float,
    thr: dict,
) -> WindowFactors:
    """Core labeler: take already-normalized pose (shape T, 20), return factors."""
    finger_flex = per_finger_flexion(pose_normed)               # (T, 5)
    state = compute_intent_state_from_finger_trajectory(finger_flex, thresholds=thr)
    median_finger = state[INTENT_SLICE_MEDIAN_FINGER]
    motion_delta = float(state[INTENT_INDEX_MOTION_DELTA])
    activity_mag = float(state[INTENT_INDEX_ACTIVITY_MAG])
    slope, mean_abs_speed = _compute_window_scalars(finger_flex, window_sec)
    return WindowFactors(
        handshape=_classify_handshape(median_finger, thr),
        fingers=_classify_fingers(median_finger, thr),
        motion=_classify_motion_delta(motion_delta, thr),
        activity=_classify_activity(activity_mag, thr),
        speed=_classify_speed(mean_abs_speed, thr),
    )


def factors_from_finger_trajectory(
    finger_flex: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> WindowFactors:
    """Decode factors from normalized per-finger flexion, shape (T, 5)."""
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    finger = np.asarray(finger_flex, dtype=np.float32)
    if finger.ndim != 2 or finger.shape[1] != NUM_FINGERS:
        raise ValueError(f"Expected finger_flex shape (T, {NUM_FINGERS}), got {finger.shape}")
    finger = np.clip(finger, 0.0, 1.0)
    state = compute_intent_state_from_finger_trajectory(finger, thresholds=thr)
    median_finger = state[INTENT_SLICE_MEDIAN_FINGER]
    motion_delta = float(state[INTENT_INDEX_MOTION_DELTA])
    activity_mag = float(state[INTENT_INDEX_ACTIVITY_MAG])
    slope, mean_abs_speed = _compute_window_scalars(finger, window_sec)
    return WindowFactors(
        handshape=_classify_handshape(median_finger, thr),
        fingers=_classify_fingers(median_finger, thr),
        motion=_classify_motion_delta(motion_delta, thr),
        activity=_classify_activity(activity_mag, thr),
        speed=_classify_speed(mean_abs_speed, thr),
    )


def derive_factors(
    pose_window: np.ndarray,
    calibration: SessionCalibration,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> WindowFactors:
    """Compute the 4 intent factors for one pose window.

    Args:
        pose_window: (T, 20) float — raw joint angles (GT or predicted).
        calibration: SessionCalibration for that session.
        window_sec: duration of the window in seconds.
        thresholds: optional override of LABEL_THRESHOLDS.
    """
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    pose_window = np.asarray(pose_window, dtype=np.float32)
    if pose_window.ndim != 2 or pose_window.shape[1] != NUM_JOINTS:
        raise ValueError(f"Expected pose_window shape (T, {NUM_JOINTS}), got {pose_window.shape}")
    normed = normalize_pose(pose_window, calibration)
    return _factors_from_normed(normed, window_sec, thr)


def derive_factors_from_normalized(
    pose_window_normed: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> WindowFactors:
    """Labeler for already-normalized pose (in [0, 1]).

    Use this at inference when the model predicts pose directly in
    normalized space — avoids a roundtrip through raw units.
    """
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    pose = np.asarray(pose_window_normed, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != NUM_JOINTS:
        raise ValueError(f"Expected pose shape (T, {NUM_JOINTS}), got {pose.shape}")
    pose = np.clip(pose, 0.0, 1.0)
    return _factors_from_normed(pose, window_sec, thr)


# ---------------------------------------------------------------------------
# Batched labeler

def derive_factors_batch(
    pose_batch: np.ndarray,
    calibrations: Sequence[SessionCalibration],
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Vectorized-over-batch labeler (raw pose input).

    Args:
        pose_batch: shape (B, T, 20) float — raw joint angles.
        calibrations: length-B sequence of SessionCalibration (one per item).
        window_sec: window duration in seconds.

    Returns:
        Dict with int64 arrays of shape (B,) for each key in PROGRAM_KEYS.
    """
    pose_batch = np.asarray(pose_batch, dtype=np.float32)
    B = pose_batch.shape[0]
    if B != len(calibrations):
        raise ValueError(f"Batch size {B} != num calibrations {len(calibrations)}")

    out = {key: np.empty(B, dtype=np.int64) for key in PROGRAM_KEYS}
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    for i in range(B):
        normed = normalize_pose(pose_batch[i], calibrations[i])
        f = _factors_from_normed(normed, window_sec, thr)
        out["HANDSHAPE"][i] = f.handshape
        out["FINGERS"][i] = f.fingers
        out["MOTION"][i] = f.motion
        out["ACTIVITY"][i] = f.activity
    return out


def derive_factors_batch_from_normalized(
    pose_batch_normed: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Batched labeler for already-normalized pose in [0, 1].

    Skips the per-session (p5, p95) normalization. Used at inference when
    the pose-regression model predicts normalized pose directly.
    """
    pose_batch_normed = np.asarray(pose_batch_normed, dtype=np.float32)
    if pose_batch_normed.ndim != 3 or pose_batch_normed.shape[2] != NUM_JOINTS:
        raise ValueError(f"Expected pose_batch shape (B, T, {NUM_JOINTS}), got {pose_batch_normed.shape}")
    B = pose_batch_normed.shape[0]
    out = {key: np.empty(B, dtype=np.int64) for key in PROGRAM_KEYS}
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    for i in range(B):
        normed = np.clip(pose_batch_normed[i], 0.0, 1.0)
        f = _factors_from_normed(normed, window_sec, thr)
        out["HANDSHAPE"][i] = f.handshape
        out["FINGERS"][i] = f.fingers
        out["MOTION"][i] = f.motion
        out["ACTIVITY"][i] = f.activity
    return out


def labeler_from_finger_trajectory_batch(
    finger_batch_normed: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Decode factors from predicted normalized finger flexion (B, T, 5)."""
    finger_batch = np.asarray(finger_batch_normed, dtype=np.float32)
    if finger_batch.ndim != 3 or finger_batch.shape[2] != NUM_FINGERS:
        raise ValueError(
            f"Expected finger batch shape (B, T, {NUM_FINGERS}), got {finger_batch.shape}"
        )
    B = finger_batch.shape[0]
    out = {key: np.empty(B, dtype=np.int64) for key in PROGRAM_KEYS}
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    for i in range(B):
        f = factors_from_finger_trajectory(finger_batch[i], window_sec=window_sec, thresholds=thr)
        out["HANDSHAPE"][i] = f.handshape
        out["FINGERS"][i] = f.fingers
        out["MOTION"][i] = f.motion
        out["ACTIVITY"][i] = f.activity
    return out


def legacy_factors_from_finger_trajectory(
    finger_flex: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> WindowFactors:
    """Decode legacy_v7 factors, including brittle SPEED, from (T, 5) flexion."""
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    finger = np.asarray(finger_flex, dtype=np.float32)
    if finger.ndim != 2 or finger.shape[1] != NUM_FINGERS:
        raise ValueError(f"Expected finger_flex shape (T, {NUM_FINGERS}), got {finger.shape}")
    finger = np.clip(finger, 0.0, 1.0)
    median_finger = np.median(finger, axis=0)
    slope, mean_abs_speed = _compute_window_scalars(finger, window_sec)
    return WindowFactors(
        handshape=_classify_handshape(median_finger, thr),
        fingers=_classify_fingers(median_finger, thr),
        motion=_classify_motion(slope, thr),
        activity=-1,
        speed=_classify_speed(mean_abs_speed, thr),
    )


def legacy_labeler_from_finger_trajectory_batch(
    finger_batch_normed: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Decode legacy_v7 factors from normalized finger flexion (B, T, 5)."""
    finger_batch = np.asarray(finger_batch_normed, dtype=np.float32)
    if finger_batch.ndim != 3 or finger_batch.shape[2] != NUM_FINGERS:
        raise ValueError(
            f"Expected finger batch shape (B, T, {NUM_FINGERS}), got {finger_batch.shape}"
        )
    B = finger_batch.shape[0]
    out = {key: np.empty(B, dtype=np.int64) for key in LEGACY_PROGRAM_KEYS}
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    for i in range(B):
        f = legacy_factors_from_finger_trajectory(finger_batch[i], window_sec=window_sec, thresholds=thr)
        out["HANDSHAPE"][i] = f.handshape
        out["FINGERS"][i] = f.fingers
        out["MOTION"][i] = f.motion
        out["SPEED"][i] = f.speed
    return out


# ---------------------------------------------------------------------------
# Window-level scalar features (v6: 18-dim layout)
#
# v5 regressed 8 aggregate scalars as an auxiliary target (weight 0.3) and
# still trained 4 factor classifiers on hard/soft labels. Real-run sMAE
# landed at 0.16 with factor F1 stuck at 0.52 — the encoder was learning
# continuous targets better than the classifiers were learning factors.
#
# v6 removes factor classification entirely. Scalars are the sole training
# objective (MSE). At inference, factors are decoded deterministically by
# `labeler_from_scalars()`. Richer supervision = per-finger slopes + speeds,
# giving 18 regression targets aligned with each factor's physics.
#
# Layout (v6, 18 dims):
#   [0]        mean_flex                         — HANDSHAPE.open gate
#   [1]        signed_slope (aggregate)          — MOTION (flex/extend/hold)
#   [2]        mean_abs_speed (aggregate)        — SPEED (slow/fast)
#   [3..7]     median per-finger flex            — HANDSHAPE.grasp, FINGERS
#   [8..12]    signed per-finger slope           — per-finger MOTION reg.
#   [13..17]   per-finger mean |dflex/dt|        — per-finger SPEED reg.
#
# The labeler only consumes [0..2] and [3..7]; dims [8..17] are dense
# co-supervision — every gradient that sharpens per-finger dynamics also
# sharpens the aggregates used by the labeler.

NUM_SCALAR_TARGETS: int = 18
SCALAR_INDEX_MEAN_FLEX: int = 0
SCALAR_INDEX_SLOPE: int = 1
SCALAR_INDEX_SPEED: int = 2
SCALAR_SLICE_MEDIAN_FINGER: slice = slice(3, 8)
SCALAR_SLICE_FINGER_SLOPE: slice = slice(8, 13)
SCALAR_SLICE_FINGER_SPEED: slice = slice(13, 18)


def _per_finger_scalars(
    finger_flex: np.ndarray,
    window_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-finger (slope, mean_abs_speed) as (5,) arrays."""
    T, F = finger_flex.shape
    if T < 2:
        return np.zeros(F, dtype=np.float32), np.zeros(F, dtype=np.float32)
    fs = float(T) / max(float(window_sec), 1e-3)
    t_sec = np.arange(T, dtype=np.float32) / fs
    dt = t_sec - t_sec.mean()
    denom = float((dt * dt).sum())
    slopes = np.zeros(F, dtype=np.float32)
    speeds = np.zeros(F, dtype=np.float32)
    for fi in range(F):
        traj = finger_flex[:, fi]
        dy = traj - traj.mean()
        slopes[fi] = float((dt * dy).sum() / denom) if denom > 1e-9 else 0.0
        speeds[fi] = float(np.abs(np.diff(traj) * fs).mean())
    return slopes, speeds


def compute_window_scalars(
    pose_window_normed: np.ndarray,
    window_sec: float = 1.0,
) -> np.ndarray:
    """Return the 18 scalar targets for a single normalized window (v6).

    See the module-level layout comment for the exact index mapping.
    """
    pose = np.asarray(pose_window_normed, dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != NUM_JOINTS:
        raise ValueError(f"Expected pose shape (T, {NUM_JOINTS}), got {pose.shape}")
    finger_flex = per_finger_flexion(pose)                             # (T, 5)
    median_finger = np.median(finger_flex, axis=0).astype(np.float32)  # (5,)
    mean_flex = float(finger_flex.mean())
    slope, mean_abs_speed = _compute_window_scalars(finger_flex, window_sec)
    finger_slopes, finger_speeds = _per_finger_scalars(finger_flex, window_sec)
    out = np.empty(NUM_SCALAR_TARGETS, dtype=np.float32)
    out[SCALAR_INDEX_MEAN_FLEX] = mean_flex
    out[SCALAR_INDEX_SLOPE] = slope
    out[SCALAR_INDEX_SPEED] = mean_abs_speed
    out[SCALAR_SLICE_MEDIAN_FINGER] = median_finger
    out[SCALAR_SLICE_FINGER_SLOPE] = finger_slopes
    out[SCALAR_SLICE_FINGER_SPEED] = finger_speeds
    return out


def compute_window_scalars_batch(
    pose_batch: np.ndarray,
    calibrations: Sequence[SessionCalibration],
    window_sec: float = 1.0,
) -> np.ndarray:
    """Batched window-scalar extraction from raw pose.

    Args:
        pose_batch: (B, T, 20) raw joint angles.
        calibrations: length-B session calibrations.
    Returns:
        (B, NUM_SCALAR_TARGETS) float32 array.
    """
    pose_batch = np.asarray(pose_batch, dtype=np.float32)
    B = pose_batch.shape[0]
    if B != len(calibrations):
        raise ValueError(f"Batch size {B} != num calibrations {len(calibrations)}")
    out = np.empty((B, NUM_SCALAR_TARGETS), dtype=np.float32)
    for i in range(B):
        normed = normalize_pose(pose_batch[i], calibrations[i])
        out[i] = compute_window_scalars(normed, window_sec=window_sec)
    return out


# ---------------------------------------------------------------------------
# Labeler-at-inference: factors ← predicted scalars (v6 primary path).
#
# Consumes only the labeler-relevant dims [0..7]; per-finger slope/speed
# dims are co-supervision, not labeler inputs.

def labeler_from_scalars(
    scalars: np.ndarray,
    thresholds: Optional[dict] = None,
) -> WindowFactors:
    """Decode legacy_v7 factor indices from an (18,) scalar vector."""
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    s = np.asarray(scalars, dtype=np.float32).reshape(-1)
    if s.shape[0] != NUM_SCALAR_TARGETS:
        raise ValueError(f"Expected scalars of length {NUM_SCALAR_TARGETS}, got {s.shape[0]}")
    median_finger = s[SCALAR_SLICE_MEDIAN_FINGER]
    return WindowFactors(
        handshape=_classify_handshape(median_finger, thr),
        fingers=_classify_fingers(median_finger, thr),
        motion=_classify_motion(float(s[SCALAR_INDEX_SLOPE]), thr),
        activity=-1,
        speed=_classify_speed(float(s[SCALAR_INDEX_SPEED]), thr),
    )


def labeler_from_pose_batch(
    pose_batch_normed: np.ndarray,
    window_sec: float = 1.0,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Decode factors from normalized predicted pose (B, T, 20) in [0, 1].

    v7 primary diagnostic path: if the model predicts pose directly
    (PoseDecoder), we can apply the same labeler used at training time
    to the predictions. Returns the usual 4-factor dict of (B,) int64
    arrays (thin wrapper around `derive_factors_batch_from_normalized`).
    """
    return derive_factors_batch_from_normalized(
        pose_batch_normed, window_sec=window_sec, thresholds=thresholds
    )


def labeler_from_scalars_batch(
    scalars: np.ndarray,
    thresholds: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Decode legacy_v7 factor indices from a (B, 18) scalar batch.

    Returns dict of (B,) int64 arrays keyed by LEGACY_PROGRAM_KEYS.
    """
    s = np.asarray(scalars, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != NUM_SCALAR_TARGETS:
        raise ValueError(f"Expected scalars shape (B, {NUM_SCALAR_TARGETS}), got {s.shape}")
    thr = thresholds if thresholds is not None else LABEL_THRESHOLDS
    B = s.shape[0]
    out = {key: np.empty(B, dtype=np.int64) for key in LEGACY_PROGRAM_KEYS}
    for i in range(B):
        mf = s[i, SCALAR_SLICE_MEDIAN_FINGER]
        out["HANDSHAPE"][i] = _classify_handshape(mf, thr)
        out["FINGERS"][i] = _classify_fingers(mf, thr)
        out["MOTION"][i] = _classify_motion(float(s[i, SCALAR_INDEX_SLOPE]), thr)
        out["SPEED"][i] = _classify_speed(float(s[i, SCALAR_INDEX_SPEED]), thr)
    return out


def _softmax_distance(distances: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax over negative distances with numeric stability."""
    t = max(float(temperature), 1e-4)
    logits = -distances / t
    logits = logits - logits.max()
    e = np.exp(logits)
    s = e.sum()
    if s <= 0.0:
        # Degenerate — return uniform.
        return np.full_like(distances, 1.0 / distances.shape[-1], dtype=np.float32)
    return (e / s).astype(np.float32)


def motion_soft_label(
    slope: float,
    thr: Optional[dict] = None,
    temperature: float = 0.04,
) -> np.ndarray:
    """Temperature-softmax soft label for MOTION from signed slope.

    Class order follows VOCAB["MOTION"] = ["extend", "flex", "hold"].

    Distances to each class centroid in slope space:
      - hold   centroid at 0
      - flex   centroid at +(hold_dead_zone + tail): slope above the dead zone
      - extend centroid at −(hold_dead_zone + tail)
    """
    thr = thr if thr is not None else LABEL_THRESHOLDS
    dead = float(thr["mo_hold_abs_vel_max"])
    # Centroids: keep them outside the dead zone, proportional to dead zone
    # so τ and centroid scale together with the threshold.
    extend_c = -dead * 2.0
    flex_c = +dead * 2.0
    hold_c = 0.0
    # Class index order must match VOCAB["MOTION"] = ["extend", "flex", "hold"].
    centroids = np.array([extend_c, flex_c, hold_c], dtype=np.float32)
    dists = np.abs(float(slope) - centroids)
    return _softmax_distance(dists, temperature)


def speed_soft_label(
    mean_abs_speed: float,
    thr: Optional[dict] = None,
    temperature: float = 0.06,
) -> np.ndarray:
    """Temperature-softmax soft label for SPEED from |dflex/dt|.

    Class order follows VOCAB["SPEED"] = ["slow", "fast"].
    """
    thr = thr if thr is not None else LABEL_THRESHOLDS
    split = float(thr["sp_slow_max"])
    # Centroids at 0.5×split (slow) and 1.5×split (fast).
    slow_c = 0.5 * split
    fast_c = 1.5 * split
    centroids = np.array([slow_c, fast_c], dtype=np.float32)
    dists = np.abs(float(mean_abs_speed) - centroids)
    return _softmax_distance(dists, temperature)


def motion_delta_soft_label(
    motion_delta: float,
    thr: Optional[dict] = None,
    temperature: float = 0.05,
) -> np.ndarray:
    """robust_v1 soft label for MOTION from endpoint signed delta."""
    thr = thr if thr is not None else LABEL_THRESHOLDS
    dead = float(thr["motion_delta_hold_max"])
    centroids = np.array([-2.0 * dead, 2.0 * dead, 0.0], dtype=np.float32)
    dists = np.abs(float(motion_delta) - centroids)
    return _softmax_distance(dists, temperature)


def activity_soft_label(
    activity_mag: float,
    thr: Optional[dict] = None,
    temperature: float = 0.05,
) -> np.ndarray:
    """robust_v1 soft label for ACTIVITY from endpoint absolute change."""
    thr = thr if thr is not None else LABEL_THRESHOLDS
    split = float(thr["activity_move_min"])
    centroids = np.array([0.5 * split, 1.5 * split], dtype=np.float32)
    dists = np.abs(float(activity_mag) - centroids)
    return _softmax_distance(dists, temperature)


def handshape_soft_label(
    median_finger: np.ndarray,
    thr: Optional[dict] = None,
    temperature: float = 0.08,
) -> np.ndarray:
    """Temperature-softmax soft label for HANDSHAPE from per-finger medians.

    Class order follows VOCAB["HANDSHAPE"] = ["open", "grasp", "flat"].

    Rather than softmaxing distance to a prototype point, we build *signed
    margins* from each class's defining rule. This makes the peak of the
    distribution agree exactly with the hard labeler, and the softness
    depends only on how close we are to the decision boundary.

      * open margin  = (open_max - mean_flex)           (positive → open wins)
      * grasp margin = min(min_flex - grasp_min, mean_flex - grasp_mean)
      * flat margin  = -max(open_margin, grasp_margin)  (flat wins when
                        neither open nor grasp has a positive margin)
    """
    thr = thr if thr is not None else LABEL_THRESHOLDS
    mf = np.asarray(median_finger, dtype=np.float32).reshape(-1)
    if mf.shape[0] != NUM_FINGERS:
        raise ValueError(f"Expected median_finger of length {NUM_FINGERS}, got {mf.shape[0]}")
    mean_flex = float(mf.mean())
    min_flex = float(mf.min())
    open_m = thr["hs_open_mean_flex_max"] - mean_flex
    grasp_m = min(
        min_flex - thr["hs_grasp_min_flex_min"],
        mean_flex - thr["hs_grasp_mean_flex_min"],
    )
    # Flat is the default class when neither open nor grasp is strictly
    # satisfied. Add a small positive bias so flat wins ties (matching
    # the hard labeler's strict `>` thresholds).
    flat_m = -max(open_m, grasp_m) + 1e-4
    margins = np.array([open_m, grasp_m, flat_m], dtype=np.float32)
    # Softmax(+margin / τ): argmax picks the same class as the hard labeler
    # when margins are distinct, and smooths near decision boundaries.
    t = max(float(temperature), 1e-4)
    logits = margins / t
    logits = logits - logits.max()
    e = np.exp(logits)
    s = e.sum()
    if s <= 0.0:
        return np.full(3, 1.0 / 3.0, dtype=np.float32)
    return (e / s).astype(np.float32)


def fingers_soft_label(
    median_finger: np.ndarray,
    thr: Optional[dict] = None,
    temperature: float = 0.08,
) -> np.ndarray:
    """Temperature-softmax soft label for FINGERS from per-finger medians.

    Class order follows VOCAB["FINGERS"] = ["all", "partial"].

    "all" wins when mean flex is high AND spread is low. Margin is the
    minimum of (mean - mean_min) and (std_max - std), i.e. how *far inside*
    the joint AND-region we are. Positive → "all", negative → "partial".
    """
    thr = thr if thr is not None else LABEL_THRESHOLDS
    mf = np.asarray(median_finger, dtype=np.float32).reshape(-1)
    if mf.shape[0] != NUM_FINGERS:
        raise ValueError(f"Expected median_finger of length {NUM_FINGERS}, got {mf.shape[0]}")
    mean_flex = float(mf.mean())
    std_flex = float(mf.std())
    # "partial" is the default. Bias it by a tiny epsilon so it wins the
    # all_margin == 0 tie (matching the hard labeler's strict `>` / `<`).
    all_margin = min(
        mean_flex - thr["fg_all_mean_min"],
        thr["fg_all_std_max"] - std_flex,
    )
    partial_margin = -all_margin + 1e-4
    margins = np.array([all_margin, partial_margin], dtype=np.float32)
    t = max(float(temperature), 1e-4)
    logits = margins / t
    logits = logits - logits.max()
    e = np.exp(logits)
    s = e.sum()
    if s <= 0.0:
        return np.full(2, 0.5, dtype=np.float32)
    return (e / s).astype(np.float32)


def soft_labels_batch(
    scalars: np.ndarray,
    thresholds: Optional[dict] = None,
    temperatures: Optional[Dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Per-factor soft-label probability vectors (v6.5 primary train target).

    Soft targets for all four factors computed from window scalars:
      * HANDSHAPE: signed-margin softmax over per-finger medians.
      * FINGERS:   signed-margin softmax over per-finger medians.
      * MOTION:    slope centroid softmax.
      * SPEED:     |dflex/dt| centroid softmax.

    The argmax of each soft vector matches the hard `labeler_from_scalars`
    output by construction (the peaked class is always the hard-label
    class); softness appears only near decision boundaries, which is
    exactly where hard labels are inconsistent.

    Args:
        scalars: (B, NUM_SCALAR_TARGETS) from `compute_window_scalars_batch`.
        temperatures: optional per-factor τ override (default 0.08/0.08/0.04/0.06).

    Returns:
        Dict[factor_key, (B, num_classes) float32], keyed by PROGRAM_KEYS.
    """
    scalars = np.asarray(scalars, dtype=np.float32)
    if scalars.ndim != 2 or scalars.shape[1] != NUM_SCALAR_TARGETS:
        raise ValueError(f"Expected scalars shape (B, {NUM_SCALAR_TARGETS}), got {scalars.shape}")
    temperatures = temperatures or {}
    tau_hand = float(temperatures.get("HANDSHAPE", 0.08))
    tau_fing = float(temperatures.get("FINGERS", 0.08))
    tau_motion = float(temperatures.get("MOTION", 0.04))
    tau_speed = float(temperatures.get("SPEED", 0.06))

    B = scalars.shape[0]
    hand = np.empty((B, len(VOCAB["HANDSHAPE"])), dtype=np.float32)
    fing = np.empty((B, len(VOCAB["FINGERS"])), dtype=np.float32)
    motion = np.empty((B, len(VOCAB["MOTION"])), dtype=np.float32)
    speed = np.empty((B, len(VOCAB["SPEED"])), dtype=np.float32)
    for i in range(B):
        mf = scalars[i, SCALAR_SLICE_MEDIAN_FINGER]
        hand[i] = handshape_soft_label(mf, thr=thresholds, temperature=tau_hand)
        fing[i] = fingers_soft_label(mf, thr=thresholds, temperature=tau_fing)
        motion[i] = motion_soft_label(
            float(scalars[i, SCALAR_INDEX_SLOPE]), thr=thresholds, temperature=tau_motion
        )
        speed[i] = speed_soft_label(
            float(scalars[i, SCALAR_INDEX_SPEED]), thr=thresholds, temperature=tau_speed
        )
    return {"HANDSHAPE": hand, "FINGERS": fing, "MOTION": motion, "SPEED": speed}


def robust_soft_labels_batch(
    intent_state: np.ndarray,
    thresholds: Optional[dict] = None,
    temperatures: Optional[Dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Primary robust_v1 soft labels from 13-D intent state."""
    state = np.asarray(intent_state, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != NUM_INTENT_STATE_TARGETS:
        raise ValueError(f"Expected intent_state shape (B, {NUM_INTENT_STATE_TARGETS}), got {state.shape}")
    temperatures = temperatures or {}
    tau_hand = float(temperatures.get("HANDSHAPE", 0.08))
    tau_fing = float(temperatures.get("FINGERS", 0.08))
    tau_motion = float(temperatures.get("MOTION", 0.05))
    tau_activity = float(temperatures.get("ACTIVITY", 0.05))

    B = state.shape[0]
    hand = np.empty((B, len(VOCAB["HANDSHAPE"])), dtype=np.float32)
    fing = np.empty((B, len(VOCAB["FINGERS"])), dtype=np.float32)
    motion = np.empty((B, len(VOCAB["MOTION"])), dtype=np.float32)
    activity = np.empty((B, len(VOCAB["ACTIVITY"])), dtype=np.float32)
    for i in range(B):
        mf = state[i, INTENT_SLICE_MEDIAN_FINGER]
        hand[i] = handshape_soft_label(mf, thr=thresholds, temperature=tau_hand)
        fing[i] = fingers_soft_label(mf, thr=thresholds, temperature=tau_fing)
        motion[i] = motion_delta_soft_label(
            float(state[i, INTENT_INDEX_MOTION_DELTA]), thr=thresholds, temperature=tau_motion
        )
        activity[i] = activity_soft_label(
            float(state[i, INTENT_INDEX_ACTIVITY_MAG]), thr=thresholds, temperature=tau_activity
        )
    return {"HANDSHAPE": hand, "FINGERS": fing, "MOTION": motion, "ACTIVITY": activity}


# ---------------------------------------------------------------------------
# Audit — class distribution over a set of labels

def label_distribution(
    factor_arrays: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute per-factor class fractions for reporting."""
    out: Dict[str, Dict[str, float]] = {}
    for factor in PROGRAM_KEYS:
        if factor not in factor_arrays:
            continue
        arr = np.asarray(factor_arrays[factor])
        total = max(len(arr), 1)
        counts: Dict[str, float] = {}
        for idx, name in IDX2FACTOR[factor].items():
            counts[name] = float((arr == idx).sum()) / total
        out[factor] = counts
    return out


__all__ = [
    "LABELER_VERSION",
    "LABEL_THRESHOLDS",
    "resolve_label_thresholds",
    "FINGER_ORDER",
    "DEFAULT_JOINT_SCHEMA_20",
    "NUM_JOINTS",
    "NUM_FINGERS",
    "NUM_INTENT_STATE_TARGETS",
    "INTENT_INDEX_MEAN_FLEX",
    "INTENT_INDEX_MOTION_DELTA",
    "INTENT_INDEX_ACTIVITY_MAG",
    "INTENT_SLICE_MEDIAN_FINGER",
    "INTENT_SLICE_DELTA_FINGER",
    "NUM_SCALAR_TARGETS",
    "SCALAR_INDEX_MEAN_FLEX",
    "SCALAR_INDEX_SLOPE",
    "SCALAR_INDEX_SPEED",
    "SCALAR_SLICE_MEDIAN_FINGER",
    "SCALAR_SLICE_FINGER_SLOPE",
    "SCALAR_SLICE_FINGER_SPEED",
    "SessionCalibration",
    "compute_session_calibration",
    "normalize_pose",
    "per_finger_flexion",
    "WindowFactors",
    "derive_factors",
    "derive_factors_from_normalized",
    "factors_from_finger_trajectory",
    "derive_factors_batch",
    "derive_factors_batch_from_normalized",
    "compute_intent_state",
    "compute_intent_state_batch",
    "compute_intent_state_from_finger_trajectory",
    "factors_from_intent_state",
    "labeler_from_intent_state_batch",
    "compute_window_scalars",
    "compute_window_scalars_batch",
    "labeler_from_scalars",
    "labeler_from_scalars_batch",
    "labeler_from_pose_batch",
    "labeler_from_finger_trajectory_batch",
    "legacy_factors_from_finger_trajectory",
    "legacy_labeler_from_finger_trajectory_batch",
    "handshape_soft_label",
    "fingers_soft_label",
    "motion_soft_label",
    "speed_soft_label",
    "motion_delta_soft_label",
    "activity_soft_label",
    "soft_labels_batch",
    "robust_soft_labels_batch",
    "label_distribution",
]
