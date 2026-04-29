"""primitive_v2 targets for calibrated pose-grounded EMG intent.

The primitive task is deliberately continuous. Instead of asking the EMG
encoder to jump directly to thresholded symbols, it predicts endpoint hand
state and endpoint change. Symbolic factors are decoded from those primitives
for zero-shot and calibration evaluation.

Layout, shape (..., 18):
    [0:5]   early_finger
    [5:10]  late_finger
    [10:15] delta_finger = late - early
    [15]    late_finger_spread = std(late_finger)
    [16]    motion_delta = mean(delta_finger)
    [17]    activity_mag = mean(abs(delta_finger))

`late_mean_flex` is intentionally derived as mean(late_finger) rather than
stored, keeping the public target at the requested 18 dimensions.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from data.label_generator import (
    LABEL_THRESHOLDS,
    SessionCalibration,
    compute_intent_state_batch,
    normalize_pose,
    per_finger_flexion,
    resolve_label_thresholds,
    robust_soft_labels_batch,
)
from data.vocab import FACTOR2IDX, PROGRAM_KEYS


NUM_PRIMITIVE_TARGETS = 18
PRIMITIVE_SLICE_EARLY = slice(0, 5)
PRIMITIVE_SLICE_LATE = slice(5, 10)
PRIMITIVE_SLICE_DELTA = slice(10, 15)
PRIMITIVE_INDEX_LATE_SPREAD = 15
PRIMITIVE_INDEX_MOTION_DELTA = 16
PRIMITIVE_INDEX_ACTIVITY_MAG = 17

PRIMITIVE_LABELS = [
    "early_thumb", "early_index", "early_middle", "early_ring", "early_little",
    "late_thumb", "late_index", "late_middle", "late_ring", "late_little",
    "delta_thumb", "delta_index", "delta_middle", "delta_ring", "delta_little",
    "late_finger_spread", "motion_delta", "activity_mag",
]


def primitive_targets_from_finger_trajectory(
    finger_normed: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Return primitive_v2 target(s) from normalized finger flexion.

    Args:
        finger_normed: `(T, 5)` or `(B, T, 5)` normalized finger flexion.
        thresholds: optional labeler thresholds; only `endpoint_frac` is used.
    """
    thr = resolve_label_thresholds({"labeler_thresholds": thresholds or {}})
    x = np.asarray(finger_normed, dtype=np.float32)
    single = x.ndim == 2
    if single:
        x = x[None, ...]
    if x.ndim != 3 or x.shape[-1] != 5:
        raise ValueError(f"Expected finger trajectory shape (T, 5) or (B, T, 5), got {x.shape}")
    x = np.clip(x, 0.0, 1.0)
    B, T, _ = x.shape
    edge = max(1, int(round(float(thr.get("endpoint_frac", LABEL_THRESHOLDS["endpoint_frac"])) * T)))
    edge = min(edge, T)
    early = np.median(x[:, :edge, :], axis=1).astype(np.float32)
    late = np.median(x[:, -edge:, :], axis=1).astype(np.float32)
    delta = (late - early).astype(np.float32)
    out = np.zeros((B, NUM_PRIMITIVE_TARGETS), dtype=np.float32)
    out[:, PRIMITIVE_SLICE_EARLY] = early
    out[:, PRIMITIVE_SLICE_LATE] = late
    out[:, PRIMITIVE_SLICE_DELTA] = delta
    out[:, PRIMITIVE_INDEX_LATE_SPREAD] = late.std(axis=1)
    out[:, PRIMITIVE_INDEX_MOTION_DELTA] = delta.mean(axis=1)
    out[:, PRIMITIVE_INDEX_ACTIVITY_MAG] = np.abs(delta).mean(axis=1)
    return out[0] if single else out


def compute_primitive_targets_batch(
    pose_batch: np.ndarray,
    calibrations: Sequence[SessionCalibration],
    thresholds: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Compute primitive_v2 targets from raw pose windows.

    Args:
        pose_batch: `(B, T, 20)` raw joint angle windows.
        calibrations: length-B session calibrations.
    """
    pose_batch = np.asarray(pose_batch, dtype=np.float32)
    if pose_batch.ndim != 3 or pose_batch.shape[-1] != 20:
        raise ValueError(f"Expected pose_batch shape (B, T, 20), got {pose_batch.shape}")
    if pose_batch.shape[0] != len(calibrations):
        raise ValueError(f"Batch size {pose_batch.shape[0]} != num calibrations {len(calibrations)}")
    fingers = []
    for i, cal in enumerate(calibrations):
        normed = normalize_pose(pose_batch[i], cal)
        fingers.append(per_finger_flexion(normed))
    return primitive_targets_from_finger_trajectory(
        np.stack(fingers, axis=0),
        thresholds=thresholds,
    )


def primitive_to_intent_state(primitive: np.ndarray) -> np.ndarray:
    """Map primitive_v2 `(B, 18)` to the existing robust 13-D intent state."""
    p = np.asarray(primitive, dtype=np.float32)
    single = p.ndim == 1
    if single:
        p = p[None, :]
    if p.ndim != 2 or p.shape[1] != NUM_PRIMITIVE_TARGETS:
        raise ValueError(f"Expected primitive shape (B, {NUM_PRIMITIVE_TARGETS}), got {p.shape}")
    late = p[:, PRIMITIVE_SLICE_LATE]
    delta = p[:, PRIMITIVE_SLICE_DELTA]
    out = np.zeros((p.shape[0], 13), dtype=np.float32)
    out[:, 0] = late.mean(axis=1)
    out[:, 1] = p[:, PRIMITIVE_INDEX_MOTION_DELTA]
    out[:, 2] = p[:, PRIMITIVE_INDEX_ACTIVITY_MAG]
    out[:, 3:8] = late
    out[:, 8:13] = delta
    return out[0] if single else out


def decode_factors_from_primitives(
    primitive: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Decode robust symbolic factors from primitive_v2 predictions."""
    thr = resolve_label_thresholds({"labeler_thresholds": thresholds or {}})
    p = np.asarray(primitive, dtype=np.float32)
    single = p.ndim == 1
    if single:
        p = p[None, :]
    if p.ndim != 2 or p.shape[1] != NUM_PRIMITIVE_TARGETS:
        raise ValueError(f"Expected primitive shape (B, {NUM_PRIMITIVE_TARGETS}), got {p.shape}")
    late = np.clip(p[:, PRIMITIVE_SLICE_LATE], 0.0, 1.0)
    motion_delta = p[:, PRIMITIVE_INDEX_MOTION_DELTA]
    activity_mag = np.maximum(p[:, PRIMITIVE_INDEX_ACTIVITY_MAG], 0.0)

    mean_flex = late.mean(axis=1)
    min_flex = late.min(axis=1)
    spread = late.std(axis=1)

    handshape = np.full(p.shape[0], FACTOR2IDX["HANDSHAPE"]["flat"], dtype=np.int64)
    handshape[mean_flex < float(thr["hs_open_mean_flex_max"])] = FACTOR2IDX["HANDSHAPE"]["open"]
    grasp = (
        (min_flex > float(thr["hs_grasp_min_flex_min"]))
        & (mean_flex > float(thr["hs_grasp_mean_flex_min"]))
    )
    handshape[grasp] = FACTOR2IDX["HANDSHAPE"]["grasp"]

    fingers = np.full(p.shape[0], FACTOR2IDX["FINGERS"]["partial"], dtype=np.int64)
    all_fingers = (
        (mean_flex > float(thr["fg_all_mean_min"]))
        & (spread < float(thr["fg_all_std_max"]))
    )
    fingers[all_fingers] = FACTOR2IDX["FINGERS"]["all"]

    dead = float(thr["motion_delta_hold_max"])
    motion = np.full(p.shape[0], FACTOR2IDX["MOTION"]["hold"], dtype=np.int64)
    motion[motion_delta < -dead] = FACTOR2IDX["MOTION"]["extend"]
    motion[motion_delta > dead] = FACTOR2IDX["MOTION"]["flex"]

    activity = np.full(p.shape[0], FACTOR2IDX["ACTIVITY"]["stable"], dtype=np.int64)
    activity[activity_mag >= float(thr["activity_move_min"])] = FACTOR2IDX["ACTIVITY"]["moving"]

    out = {
        "HANDSHAPE": handshape,
        "FINGERS": fingers,
        "MOTION": motion,
        "ACTIVITY": activity,
    }
    if single:
        return {k: v[:1] for k, v in out.items()}
    return out


def primitive_soft_labels_batch(
    primitive: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
    temperatures: Optional[Mapping[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Soft labels for primitive_v2, reusing the robust intent-state smoother."""
    state = primitive_to_intent_state(primitive)
    return robust_soft_labels_batch(
        state,
        thresholds=resolve_label_thresholds({"labeler_thresholds": thresholds or {}}),
        temperatures=temperatures,
    )


def primitive_to_intent_state_torch(primitive):
    """Torch equivalent of `primitive_to_intent_state`."""
    import torch

    late = primitive[..., PRIMITIVE_SLICE_LATE]
    delta = primitive[..., PRIMITIVE_SLICE_DELTA]
    parts = [
        late.mean(dim=-1, keepdim=True),
        primitive[..., PRIMITIVE_INDEX_MOTION_DELTA:PRIMITIVE_INDEX_MOTION_DELTA + 1],
        primitive[..., PRIMITIVE_INDEX_ACTIVITY_MAG:PRIMITIVE_INDEX_ACTIVITY_MAG + 1],
        late,
        delta,
    ]
    return torch.cat(parts, dim=-1)


__all__ = [
    "NUM_PRIMITIVE_TARGETS",
    "PRIMITIVE_LABELS",
    "PRIMITIVE_SLICE_EARLY",
    "PRIMITIVE_SLICE_LATE",
    "PRIMITIVE_SLICE_DELTA",
    "PRIMITIVE_INDEX_LATE_SPREAD",
    "PRIMITIVE_INDEX_MOTION_DELTA",
    "PRIMITIVE_INDEX_ACTIVITY_MAG",
    "primitive_targets_from_finger_trajectory",
    "compute_primitive_targets_batch",
    "primitive_to_intent_state",
    "primitive_to_intent_state_torch",
    "decode_factors_from_primitives",
    "primitive_soft_labels_batch",
]
