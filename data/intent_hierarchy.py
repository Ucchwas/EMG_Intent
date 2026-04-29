"""hier_intent_v1 labels and continuous state.

The previous primitive_v2 path mixed two posture definitions: primary labels
were decoded from the late endpoint, while robust_v1 diagnostics used the
full-window median. This module makes the public intent task internally
consistent:

  * HANDSHAPE/FINGERS come from the full-window median posture.
  * ACTIVITY comes from endpoint absolute change.
  * MOTION is hierarchical: hold whenever ACTIVITY is stable; otherwise the
    signed endpoint delta chooses extend/flex.

Continuous state layout, shape (..., 24):
    [0:5]   median_finger
    [5:10]  early_finger
    [10:15] late_finger
    [15:20] delta_finger = late - early
    [20]    mean_flex = mean(median_finger)
    [21]    spread = std(median_finger)
    [22]    motion_delta = mean(delta_finger)
    [23]    activity_mag = mean(abs(delta_finger))
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from data.label_generator import (
    LABEL_THRESHOLDS,
    NUM_FINGERS,
    NUM_INTENT_STATE_TARGETS,
    NUM_JOINTS,
    SessionCalibration,
    normalize_pose,
    per_finger_flexion,
    resolve_label_thresholds,
    robust_soft_labels_batch,
)
from data.vocab import FACTOR2IDX, PROGRAM_KEYS, VOCAB


NUM_HIER_INTENT_TARGETS = 24
HIER_SLICE_MEDIAN = slice(0, 5)
HIER_SLICE_EARLY = slice(5, 10)
HIER_SLICE_LATE = slice(10, 15)
HIER_SLICE_DELTA = slice(15, 20)
HIER_INDEX_MEAN_FLEX = 20
HIER_INDEX_SPREAD = 21
HIER_INDEX_MOTION_DELTA = 22
HIER_INDEX_ACTIVITY_MAG = 23

DIRECTION_CLASSES = ("extend", "flex")
DIRECTION_EXTEND = 0
DIRECTION_FLEX = 1

HIER_INTENT_LABELS = [
    "median_thumb", "median_index", "median_middle", "median_ring", "median_little",
    "early_thumb", "early_index", "early_middle", "early_ring", "early_little",
    "late_thumb", "late_index", "late_middle", "late_ring", "late_little",
    "delta_thumb", "delta_index", "delta_middle", "delta_ring", "delta_little",
    "mean_flex", "spread", "motion_delta", "activity_mag",
]


def _thresholds(thresholds: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    return resolve_label_thresholds({"labeler_thresholds": thresholds or {}})


def hier_state_from_finger_trajectory(
    finger_normed: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Return hier_intent_v1 state from normalized finger flexion.

    Args:
        finger_normed: `(T, 5)` or `(B, T, 5)` normalized finger flexion.
    """
    thr = _thresholds(thresholds)
    x = np.asarray(finger_normed, dtype=np.float32)
    single = x.ndim == 2
    if single:
        x = x[None, ...]
    if x.ndim != 3 or x.shape[-1] != NUM_FINGERS:
        raise ValueError(f"Expected finger trajectory shape (T, 5) or (B, T, 5), got {x.shape}")
    x = np.clip(x, 0.0, 1.0)
    B, T, _ = x.shape
    edge = max(3, int(round(float(thr.get("endpoint_frac", LABEL_THRESHOLDS["endpoint_frac"])) * T)))
    edge = min(edge, T)

    median = np.median(x, axis=1).astype(np.float32)
    early = np.median(x[:, :edge, :], axis=1).astype(np.float32)
    late = np.median(x[:, -edge:, :], axis=1).astype(np.float32)
    delta = (late - early).astype(np.float32)

    out = np.empty((B, NUM_HIER_INTENT_TARGETS), dtype=np.float32)
    out[:, HIER_SLICE_MEDIAN] = median
    out[:, HIER_SLICE_EARLY] = early
    out[:, HIER_SLICE_LATE] = late
    out[:, HIER_SLICE_DELTA] = delta
    out[:, HIER_INDEX_MEAN_FLEX] = median.mean(axis=1)
    out[:, HIER_INDEX_SPREAD] = median.std(axis=1)
    out[:, HIER_INDEX_MOTION_DELTA] = delta.mean(axis=1)
    out[:, HIER_INDEX_ACTIVITY_MAG] = np.abs(delta).mean(axis=1)
    return out[0] if single else out


def compute_hier_state_batch(
    pose_batch: np.ndarray,
    calibrations: Sequence[SessionCalibration],
    thresholds: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Compute hier_intent_v1 state from raw pose windows."""
    pose_batch = np.asarray(pose_batch, dtype=np.float32)
    if pose_batch.ndim != 3 or pose_batch.shape[-1] != NUM_JOINTS:
        raise ValueError(f"Expected pose_batch shape (B, T, {NUM_JOINTS}), got {pose_batch.shape}")
    if pose_batch.shape[0] != len(calibrations):
        raise ValueError(f"Batch size {pose_batch.shape[0]} != num calibrations {len(calibrations)}")
    fingers = []
    for i, cal in enumerate(calibrations):
        fingers.append(per_finger_flexion(normalize_pose(pose_batch[i], cal)))
    return hier_state_from_finger_trajectory(np.stack(fingers, axis=0), thresholds=thresholds)


def hier_state_to_intent_state(state: np.ndarray) -> np.ndarray:
    """Map 24-D hier_intent_v1 state to the existing 13-D robust state."""
    s = np.asarray(state, dtype=np.float32)
    single = s.ndim == 1
    if single:
        s = s[None, :]
    if s.ndim != 2 or s.shape[1] != NUM_HIER_INTENT_TARGETS:
        raise ValueError(f"Expected hier state shape (B, {NUM_HIER_INTENT_TARGETS}), got {s.shape}")
    out = np.empty((s.shape[0], NUM_INTENT_STATE_TARGETS), dtype=np.float32)
    out[:, 0] = s[:, HIER_INDEX_MEAN_FLEX]
    out[:, 1] = s[:, HIER_INDEX_MOTION_DELTA]
    out[:, 2] = s[:, HIER_INDEX_ACTIVITY_MAG]
    out[:, 3:8] = s[:, HIER_SLICE_MEDIAN]
    out[:, 8:13] = s[:, HIER_SLICE_DELTA]
    return out[0] if single else out


def decode_hierarchical_factors(
    state: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Decode hierarchical symbolic factors from 24-D state."""
    thr = _thresholds(thresholds)
    s = np.asarray(state, dtype=np.float32)
    single = s.ndim == 1
    if single:
        s = s[None, :]
    if s.ndim != 2 or s.shape[1] != NUM_HIER_INTENT_TARGETS:
        raise ValueError(f"Expected hier state shape (B, {NUM_HIER_INTENT_TARGETS}), got {s.shape}")

    median = np.clip(s[:, HIER_SLICE_MEDIAN], 0.0, 1.0)
    mean_flex = median.mean(axis=1)
    min_flex = median.min(axis=1)
    spread = median.std(axis=1)
    motion_delta = s[:, HIER_INDEX_MOTION_DELTA]
    activity_mag = np.maximum(s[:, HIER_INDEX_ACTIVITY_MAG], 0.0)

    handshape = np.full(s.shape[0], FACTOR2IDX["HANDSHAPE"]["flat"], dtype=np.int64)
    handshape[mean_flex < float(thr["hs_open_mean_flex_max"])] = FACTOR2IDX["HANDSHAPE"]["open"]
    grasp = (
        (min_flex > float(thr["hs_grasp_min_flex_min"]))
        & (mean_flex > float(thr["hs_grasp_mean_flex_min"]))
    )
    handshape[grasp] = FACTOR2IDX["HANDSHAPE"]["grasp"]

    fingers = np.full(s.shape[0], FACTOR2IDX["FINGERS"]["partial"], dtype=np.int64)
    all_fingers = (
        (mean_flex > float(thr["fg_all_mean_min"]))
        & (spread < float(thr["fg_all_std_max"]))
    )
    fingers[all_fingers] = FACTOR2IDX["FINGERS"]["all"]

    activity = np.full(s.shape[0], FACTOR2IDX["ACTIVITY"]["stable"], dtype=np.int64)
    moving = activity_mag >= float(thr["activity_move_min"])
    activity[moving] = FACTOR2IDX["ACTIVITY"]["moving"]

    motion = np.full(s.shape[0], FACTOR2IDX["MOTION"]["hold"], dtype=np.int64)
    motion[moving & (motion_delta < 0.0)] = FACTOR2IDX["MOTION"]["extend"]
    motion[moving & (motion_delta >= 0.0)] = FACTOR2IDX["MOTION"]["flex"]

    out = {
        "HANDSHAPE": handshape,
        "FINGERS": fingers,
        "MOTION": motion,
        "ACTIVITY": activity,
    }
    if single:
        return {k: v[:1] for k, v in out.items()}
    return out


def direction_from_hier_state(
    state: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(direction_label, direction_mask)` for moving windows."""
    thr = _thresholds(thresholds)
    s = np.asarray(state, dtype=np.float32)
    single = s.ndim == 1
    if single:
        s = s[None, :]
    if s.ndim != 2 or s.shape[1] != NUM_HIER_INTENT_TARGETS:
        raise ValueError(f"Expected hier state shape (B, {NUM_HIER_INTENT_TARGETS}), got {s.shape}")
    mask = s[:, HIER_INDEX_ACTIVITY_MAG] >= float(thr["activity_move_min"])
    label = np.zeros((s.shape[0],), dtype=np.int64)
    label[s[:, HIER_INDEX_MOTION_DELTA] >= 0.0] = DIRECTION_FLEX
    return (label[:1], mask[:1]) if single else (label, mask)


def hierarchical_soft_labels_batch(
    state: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
    temperatures: Optional[Mapping[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Soft labels for hier_intent_v1.

    The robust smoother is reused for posture/activity. MOTION is then made
    hierarchical by assigning hold probability from ACTIVITY.stable and
    splitting moving probability between extend/flex according to direction.
    This keeps soft targets consistent with the hard labels.
    """
    thr = _thresholds(thresholds)
    s = np.asarray(state, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != NUM_HIER_INTENT_TARGETS:
        raise ValueError(f"Expected hier state shape (B, {NUM_HIER_INTENT_TARGETS}), got {s.shape}")
    soft = robust_soft_labels_batch(
        hier_state_to_intent_state(s),
        thresholds=thr,
        temperatures=dict(temperatures or {}),
    )
    motion = np.empty((s.shape[0], len(VOCAB["MOTION"])), dtype=np.float32)
    activity = soft["ACTIVITY"]
    tau = max(float((temperatures or {}).get("MOTION", 0.05)), 1e-4)
    md = s[:, HIER_INDEX_MOTION_DELTA]
    # Two-way direction softmax. Class order is extend, flex.
    dir_logits = np.stack([-md, md], axis=1) / tau
    dir_logits = dir_logits - dir_logits.max(axis=1, keepdims=True)
    dir_prob = np.exp(dir_logits)
    dir_prob = dir_prob / np.maximum(dir_prob.sum(axis=1, keepdims=True), 1e-8)
    motion[:, FACTOR2IDX["MOTION"]["hold"]] = activity[:, FACTOR2IDX["ACTIVITY"]["stable"]]
    moving_prob = activity[:, FACTOR2IDX["ACTIVITY"]["moving"]]
    motion[:, FACTOR2IDX["MOTION"]["extend"]] = moving_prob * dir_prob[:, DIRECTION_EXTEND]
    motion[:, FACTOR2IDX["MOTION"]["flex"]] = moving_prob * dir_prob[:, DIRECTION_FLEX]
    soft["MOTION"] = motion.astype(np.float32)
    return soft


def hier_labeler_from_finger_trajectory_batch(
    finger_batch_normed: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Decode hier_intent_v1 factors from normalized finger trajectories."""
    state = hier_state_from_finger_trajectory(finger_batch_normed, thresholds=thresholds)
    return decode_hierarchical_factors(state, thresholds=thresholds)


def hier_labeler_from_pose_batch(
    pose_batch_normed: np.ndarray,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Decode hier_intent_v1 factors from normalized predicted pose."""
    pose = np.asarray(pose_batch_normed, dtype=np.float32)
    if pose.ndim != 3 or pose.shape[-1] != NUM_JOINTS:
        raise ValueError(f"Expected pose batch shape (B, T, {NUM_JOINTS}), got {pose.shape}")
    fingers = np.stack([per_finger_flexion(np.clip(p, 0.0, 1.0)) for p in pose], axis=0)
    return hier_labeler_from_finger_trajectory_batch(fingers, thresholds=thresholds)


def hier_state_to_intent_state_torch(state):
    """Torch equivalent of `hier_state_to_intent_state`."""
    import torch

    parts = [
        state[..., HIER_INDEX_MEAN_FLEX:HIER_INDEX_MEAN_FLEX + 1],
        state[..., HIER_INDEX_MOTION_DELTA:HIER_INDEX_MOTION_DELTA + 1],
        state[..., HIER_INDEX_ACTIVITY_MAG:HIER_INDEX_ACTIVITY_MAG + 1],
        state[..., HIER_SLICE_MEDIAN],
        state[..., HIER_SLICE_DELTA],
    ]
    return torch.cat(parts, dim=-1)


def compose_motion_logits(activity_logits, direction_logits):
    """Compose hierarchical MOTION logits in order extend/flex/hold."""
    import torch

    stable_idx = FACTOR2IDX["ACTIVITY"]["stable"]
    moving_idx = FACTOR2IDX["ACTIVITY"]["moving"]
    hold = activity_logits[..., stable_idx]
    extend = activity_logits[..., moving_idx] + direction_logits[..., DIRECTION_EXTEND]
    flex = activity_logits[..., moving_idx] + direction_logits[..., DIRECTION_FLEX]
    return torch.stack([extend, flex, hold], dim=-1)


__all__ = [
    "NUM_HIER_INTENT_TARGETS",
    "HIER_INTENT_LABELS",
    "HIER_SLICE_MEDIAN",
    "HIER_SLICE_EARLY",
    "HIER_SLICE_LATE",
    "HIER_SLICE_DELTA",
    "HIER_INDEX_MEAN_FLEX",
    "HIER_INDEX_SPREAD",
    "HIER_INDEX_MOTION_DELTA",
    "HIER_INDEX_ACTIVITY_MAG",
    "DIRECTION_CLASSES",
    "DIRECTION_EXTEND",
    "DIRECTION_FLEX",
    "hier_state_from_finger_trajectory",
    "compute_hier_state_batch",
    "hier_state_to_intent_state",
    "hier_state_to_intent_state_torch",
    "decode_hierarchical_factors",
    "direction_from_hier_state",
    "hierarchical_soft_labels_batch",
    "hier_labeler_from_finger_trajectory_batch",
    "hier_labeler_from_pose_batch",
    "compose_motion_logits",
]
