"""Unit tests for the session-normalized pose-first labeler (v4 taxonomy).

Synthetic pose windows are constructed at known per-finger flexion levels
on the normalized [0, 1] scale, using an identity `SessionCalibration`
(p5=0, p95=1) so normalization is a no-op. Each test verifies that
`derive_factors` returns the expected class index for one of the 4 factors.

v4 taxonomy: HANDSHAPE={open,grasp,flat}, FINGERS={all,partial},
MOTION={extend,flex,hold}, SPEED={slow,fast}.
"""

from __future__ import annotations

import unittest
from typing import Mapping

import numpy as np

from data.label_generator import (
    DEFAULT_JOINT_SCHEMA_20,
    FINGER_ORDER,
    LABEL_THRESHOLDS,
    NUM_JOINTS,
    NUM_INTENT_STATE_TARGETS,
    NUM_SCALAR_TARGETS,
    SCALAR_INDEX_MEAN_FLEX,
    SCALAR_INDEX_SLOPE,
    SCALAR_INDEX_SPEED,
    SCALAR_SLICE_FINGER_SLOPE,
    SCALAR_SLICE_FINGER_SPEED,
    SCALAR_SLICE_MEDIAN_FINGER,
    SessionCalibration,
    compute_intent_state_batch,
    compute_session_calibration,
    compute_window_scalars,
    compute_window_scalars_batch,
    derive_factors,
    derive_factors_batch,
    derive_factors_batch_from_normalized,
    derive_factors_from_normalized,
    fingers_soft_label,
    factors_from_finger_trajectory,
    labeler_from_intent_state_batch,
    legacy_factors_from_finger_trajectory,
    handshape_soft_label,
    label_distribution,
    labeler_from_finger_trajectory_batch,
    labeler_from_pose_batch,
    labeler_from_scalars,
    labeler_from_scalars_batch,
    motion_soft_label,
    motion_delta_soft_label,
    normalize_pose,
    per_finger_flexion,
    resolve_label_thresholds,
    robust_soft_labels_batch,
    soft_labels_batch,
    speed_soft_label,
    activity_soft_label,
)
from data.vocab import FACTOR2IDX, LEGACY_PROGRAM_KEYS, PROGRAM_KEYS, VOCAB


def _identity_calibration() -> SessionCalibration:
    return SessionCalibration(
        p5=np.zeros(NUM_JOINTS, dtype=np.float32),
        p95=np.ones(NUM_JOINTS, dtype=np.float32),
    )


def _pose_from_levels(levels: Mapping[str, float], steps: int = 30) -> np.ndarray:
    """Build a (steps, 20) constant-pose window from per-finger flexion levels."""
    window = np.zeros((steps, NUM_JOINTS), dtype=np.float32)
    for finger in FINGER_ORDER:
        level = float(levels.get(finger, 0.0))
        for j in DEFAULT_JOINT_SCHEMA_20[finger]:
            window[:, j] = level
    return window


def _transition_pose(
    start: Mapping[str, float],
    end: Mapping[str, float],
    steps: int = 30,
) -> np.ndarray:
    """Linear transition from `start` levels to `end` levels over `steps`."""
    start_w = _pose_from_levels(start, steps=1)[0]
    end_w = _pose_from_levels(end, steps=1)[0]
    alphas = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    return ((1.0 - alphas) * start_w[None, :] + alphas * end_w[None, :]).astype(np.float32)


class LabelerHandshapeTests(unittest.TestCase):
    def setUp(self):
        self.cal = _identity_calibration()

    def _handshape(self, window: np.ndarray) -> int:
        return derive_factors(window, self.cal, window_sec=1.0).handshape

    def test_open_low_flex(self):
        # Uniform low flexion — below hs_open_mean_flex_max (0.32).
        window = _pose_from_levels({"thumb": 0.10, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10})
        self.assertEqual(self._handshape(window), FACTOR2IDX["HANDSHAPE"]["open"])

    def test_grasp_high_uniform(self):
        # Uniform high flexion — min > 0.40 and mean > 0.50 → grasp.
        window = _pose_from_levels({"thumb": 0.70, "index": 0.70, "middle": 0.70, "ring": 0.70, "little": 0.70})
        self.assertEqual(self._handshape(window), FACTOR2IDX["HANDSHAPE"]["grasp"])

    def test_flat_intermediate_uniform(self):
        # Intermediate uniform flexion — not open, fails grasp mean threshold → flat.
        window = _pose_from_levels({"thumb": 0.40, "index": 0.40, "middle": 0.40, "ring": 0.40, "little": 0.40})
        self.assertEqual(self._handshape(window), FACTOR2IDX["HANDSHAPE"]["flat"])

    def test_flat_asymmetric(self):
        # Mean above 0.32 but min too low for grasp → flat.
        window = _pose_from_levels({"thumb": 0.90, "index": 0.50, "middle": 0.30, "ring": 0.30, "little": 0.30})
        self.assertEqual(self._handshape(window), FACTOR2IDX["HANDSHAPE"]["flat"])


class LabelerFingersTests(unittest.TestCase):
    def setUp(self):
        self.cal = _identity_calibration()

    def _fingers(self, window: np.ndarray) -> int:
        return derive_factors(window, self.cal, window_sec=1.0).fingers

    def test_all_uniform(self):
        # mean > 0.40, std ≈ 0 → all.
        window = _pose_from_levels({"thumb": 0.60, "index": 0.60, "middle": 0.60, "ring": 0.60, "little": 0.60})
        self.assertEqual(self._fingers(window), FACTOR2IDX["FINGERS"]["all"])

    def test_partial_asymmetric(self):
        # High spread across fingers — std > 0.12 → partial.
        window = _pose_from_levels({"thumb": 0.20, "index": 0.80, "middle": 0.20, "ring": 0.80, "little": 0.20})
        self.assertEqual(self._fingers(window), FACTOR2IDX["FINGERS"]["partial"])

    def test_partial_low_mean(self):
        # Mean below 0.40 — fails the "all" mean threshold → partial.
        window = _pose_from_levels({"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20})
        self.assertEqual(self._fingers(window), FACTOR2IDX["FINGERS"]["partial"])


class LabelerMotionTests(unittest.TestCase):
    def setUp(self):
        self.cal = _identity_calibration()

    def _motion(self, window: np.ndarray) -> int:
        return derive_factors(window, self.cal, window_sec=1.0).motion

    def test_hold_static(self):
        window = _pose_from_levels({"thumb": 0.45, "index": 0.45, "middle": 0.45, "ring": 0.45, "little": 0.45})
        self.assertEqual(self._motion(window), FACTOR2IDX["MOTION"]["hold"])

    def test_close_rising(self):
        # Rising 0.2 → 0.8 over 1s → slope ≈ +0.6 → close (>> 0.08 threshold).
        window = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        self.assertEqual(self._motion(window), FACTOR2IDX["MOTION"]["flex"])

    def test_open_falling(self):
        # Falling 0.85 → 0.15 over 1s → slope ≈ −0.7 → open.
        window = _transition_pose(
            {"thumb": 0.85, "index": 0.85, "middle": 0.85, "ring": 0.85, "little": 0.85},
            {"thumb": 0.15, "index": 0.15, "middle": 0.15, "ring": 0.15, "little": 0.15},
        )
        self.assertEqual(self._motion(window), FACTOR2IDX["MOTION"]["extend"])

    def test_hold_dead_zone(self):
        # Tiny slope (< 0.08) stays in hold despite a positive sign.
        window = _transition_pose(
            {"thumb": 0.45, "index": 0.45, "middle": 0.45, "ring": 0.45, "little": 0.45},
            {"thumb": 0.48, "index": 0.48, "middle": 0.48, "ring": 0.48, "little": 0.48},
        )
        self.assertEqual(self._motion(window), FACTOR2IDX["MOTION"]["hold"])


class LabelerSpeedTests(unittest.TestCase):
    def setUp(self):
        self.cal = _identity_calibration()

    def _speed(self, window: np.ndarray) -> int:
        return derive_factors(window, self.cal, window_sec=1.0).speed

    def test_slow_static(self):
        window = _pose_from_levels({"thumb": 0.40, "index": 0.40, "middle": 0.40, "ring": 0.40, "little": 0.40})
        self.assertEqual(self._speed(window), FACTOR2IDX["SPEED"]["slow"])

    def test_fast_rising(self):
        # 0.2 → 0.8 over 1s → |dflex/dt| ≈ 0.6 → fast.
        window = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        self.assertEqual(self._speed(window), FACTOR2IDX["SPEED"]["fast"])

    def test_slow_small_transition(self):
        # 0.40 → 0.50 over 1s → |dflex/dt| ≈ 0.10 → below 0.15 → slow.
        window = _transition_pose(
            {"thumb": 0.40, "index": 0.40, "middle": 0.40, "ring": 0.40, "little": 0.40},
            {"thumb": 0.50, "index": 0.50, "middle": 0.50, "ring": 0.50, "little": 0.50},
        )
        self.assertEqual(self._speed(window), FACTOR2IDX["SPEED"]["slow"])


class LabelerActivityTests(unittest.TestCase):
    def setUp(self):
        self.cal = _identity_calibration()

    def _activity(self, window: np.ndarray) -> int:
        return derive_factors(window, self.cal, window_sec=1.0).activity

    def test_stable_static(self):
        window = _pose_from_levels({"thumb": 0.40, "index": 0.40, "middle": 0.40, "ring": 0.40, "little": 0.40})
        self.assertEqual(self._activity(window), FACTOR2IDX["ACTIVITY"]["stable"])

    def test_moving_endpoint_change(self):
        window = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        self.assertEqual(self._activity(window), FACTOR2IDX["ACTIVITY"]["moving"])

    def test_small_endpoint_change_stable(self):
        window = _transition_pose(
            {"thumb": 0.40, "index": 0.40, "middle": 0.40, "ring": 0.40, "little": 0.40},
            {"thumb": 0.45, "index": 0.45, "middle": 0.45, "ring": 0.45, "little": 0.45},
        )
        self.assertEqual(self._activity(window), FACTOR2IDX["ACTIVITY"]["stable"])


class LabelerScaleInvarianceTests(unittest.TestCase):
    def test_session_normalization_absorbs_scale(self):
        """Same pose at different raw scales should produce identical factors
        when each session's (p5, p95) is computed from its own distribution."""
        base = _transition_pose(
            {"thumb": 0.25, "index": 0.25, "middle": 0.25, "ring": 0.25, "little": 0.25},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        support_small = np.concatenate(
            [
                _pose_from_levels({"thumb": 0.00, "index": 0.00, "middle": 0.00, "ring": 0.00, "little": 0.00}, steps=64),
                _pose_from_levels({"thumb": 1.00, "index": 1.00, "middle": 1.00, "ring": 1.00, "little": 1.00}, steps=64),
                base,
            ],
            axis=0,
        )
        support_large = support_small * 1.5
        cal_small = compute_session_calibration(support_small)
        cal_large = compute_session_calibration(support_large)

        f_small = derive_factors(base, cal_small, window_sec=1.0)
        f_large = derive_factors(base * 1.5, cal_large, window_sec=1.0)
        self.assertEqual(f_small.to_dict(), f_large.to_dict())


class LabelerBatchTests(unittest.TestCase):
    def test_batch_matches_single(self):
        cal = _identity_calibration()
        w_open = _pose_from_levels({"thumb": 0.05, "index": 0.05, "middle": 0.05, "ring": 0.05, "little": 0.05})
        w_grasp = _pose_from_levels({"thumb": 0.70, "index": 0.70, "middle": 0.70, "ring": 0.70, "little": 0.70})
        w_flat = _pose_from_levels({"thumb": 0.40, "index": 0.40, "middle": 0.40, "ring": 0.40, "little": 0.40})
        batch = np.stack([w_open, w_grasp, w_flat], axis=0)
        out = derive_factors_batch(batch, [cal, cal, cal], window_sec=1.0)

        for key in PROGRAM_KEYS:
            self.assertEqual(out[key].shape, (3,))
            self.assertEqual(out[key].dtype, np.int64)

        self.assertEqual(out["HANDSHAPE"][0], FACTOR2IDX["HANDSHAPE"]["open"])
        self.assertEqual(out["HANDSHAPE"][1], FACTOR2IDX["HANDSHAPE"]["grasp"])
        self.assertEqual(out["HANDSHAPE"][2], FACTOR2IDX["HANDSHAPE"]["flat"])

    def test_batch_size_mismatch_raises(self):
        cal = _identity_calibration()
        batch = np.zeros((3, 30, NUM_JOINTS), dtype=np.float32)
        with self.assertRaises(ValueError):
            derive_factors_batch(batch, [cal, cal], window_sec=1.0)

    def test_batch_from_normalized_matches_raw(self):
        """Given identity calibration, the normalized-input variant must
        agree with the raw-input variant — they are the same function."""
        cal = _identity_calibration()
        windows = [
            _pose_from_levels({"thumb": 0.10, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10}),
            _pose_from_levels({"thumb": 0.70, "index": 0.70, "middle": 0.70, "ring": 0.70, "little": 0.70}),
            _transition_pose(
                {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
                {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
            ),
        ]
        batch = np.stack(windows, axis=0)
        raw = derive_factors_batch(batch, [cal, cal, cal], window_sec=1.0)
        normed = derive_factors_batch_from_normalized(batch, window_sec=1.0)
        for key in PROGRAM_KEYS:
            np.testing.assert_array_equal(raw[key], normed[key])


class LabelerNormalizedInferenceTests(unittest.TestCase):
    def test_normalized_clipping(self):
        """Values outside [0,1] are clipped before the labeler runs."""
        window = np.full((30, NUM_JOINTS), 1.5, dtype=np.float32)   # clipped → 1.0 → grasp
        f = derive_factors_from_normalized(window, window_sec=1.0)
        self.assertEqual(f.handshape, FACTOR2IDX["HANDSHAPE"]["grasp"])

        window_low = np.full((30, NUM_JOINTS), -0.5, dtype=np.float32)  # clipped → 0.0 → open
        f_low = derive_factors_from_normalized(window_low, window_sec=1.0)
        self.assertEqual(f_low.handshape, FACTOR2IDX["HANDSHAPE"]["open"])


class LabelerHelperTests(unittest.TestCase):
    def test_normalize_pose_is_clipped_to_unit(self):
        cal = _identity_calibration()
        pose = np.full((4, NUM_JOINTS), 1.5, dtype=np.float32)  # above p95 → clipped to 1
        normed = normalize_pose(pose, cal)
        self.assertTrue(np.all(normed == 1.0))

        pose_low = np.full((4, NUM_JOINTS), -0.5, dtype=np.float32)  # below p5 → clipped to 0
        normed_low = normalize_pose(pose_low, cal)
        self.assertTrue(np.all(normed_low == 0.0))

    def test_per_finger_flexion_shape(self):
        cal = _identity_calibration()
        window = _pose_from_levels({"thumb": 0.2, "index": 0.4, "middle": 0.6, "ring": 0.8, "little": 1.0})
        normed = normalize_pose(window, cal)
        ff = per_finger_flexion(normed)
        self.assertEqual(ff.shape, (window.shape[0], 5))
        np.testing.assert_allclose(ff[0], [0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-6)

    def test_label_distribution_sums_to_one(self):
        arrs = {
            "HANDSHAPE": np.array([0, 0, 1, 2, 2, 1], dtype=np.int64),
            "FINGERS":   np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
            "MOTION":    np.array([0, 1, 2, 0, 1, 2], dtype=np.int64),
            "ACTIVITY":  np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
        }
        dist = label_distribution(arrs)
        for factor, counts in dist.items():
            self.assertAlmostEqual(sum(counts.values()), 1.0, places=6)

    def test_thresholds_are_readable(self):
        # Spot-check v4 constants haven't been accidentally renamed.
        for key in (
            "hs_open_mean_flex_max",
            "hs_grasp_min_flex_min",
            "hs_grasp_mean_flex_min",
            "fg_all_mean_min",
            "fg_all_std_max",
            "mo_hold_abs_vel_max",
            "sp_slow_max",
            "motion_delta_hold_max",
            "activity_move_min",
        ):
            self.assertIn(key, LABEL_THRESHOLDS)

    def test_resolve_label_thresholds_merges_config_override(self):
        thr = resolve_label_thresholds({
            "labeler": {"thresholds": {"activity_move_min": 0.09, "motion_delta_hold_max": 0.03}}
        })
        self.assertAlmostEqual(thr["activity_move_min"], 0.09)
        self.assertAlmostEqual(thr["motion_delta_hold_max"], 0.03)
        self.assertAlmostEqual(thr["fg_all_std_max"], LABEL_THRESHOLDS["fg_all_std_max"])

    def test_resolve_label_thresholds_rejects_unknown_key(self):
        with self.assertRaises(ValueError):
            resolve_label_thresholds({"labeler_thresholds": {"bad_threshold": 1.0}})


class ScalarLayoutTests(unittest.TestCase):
    def setUp(self):
        self.cal = _identity_calibration()

    def test_scalar_target_count_is_18(self):
        self.assertEqual(NUM_SCALAR_TARGETS, 18)

    def test_intent_state_target_count_is_13(self):
        self.assertEqual(NUM_INTENT_STATE_TARGETS, 13)

    def test_compute_window_scalars_shape_and_layout(self):
        window = _pose_from_levels(
            {"thumb": 0.10, "index": 0.20, "middle": 0.30, "ring": 0.40, "little": 0.50}
        )
        s = compute_window_scalars(window, window_sec=1.0)
        self.assertEqual(s.shape, (NUM_SCALAR_TARGETS,))
        # Static window: slope and speed should be essentially zero.
        self.assertAlmostEqual(float(s[SCALAR_INDEX_SLOPE]), 0.0, places=4)
        self.assertAlmostEqual(float(s[SCALAR_INDEX_SPEED]), 0.0, places=4)
        # Median per finger should recover the per-finger levels.
        expected_medians = np.array([0.10, 0.20, 0.30, 0.40, 0.50], dtype=np.float32)
        np.testing.assert_allclose(
            s[SCALAR_SLICE_MEDIAN_FINGER], expected_medians, atol=1e-5
        )
        # Mean flex = mean of per-finger medians for a uniform window.
        self.assertAlmostEqual(
            float(s[SCALAR_INDEX_MEAN_FLEX]), float(expected_medians.mean()), places=4
        )
        # Per-finger slopes + speeds zero on a static window.
        np.testing.assert_allclose(
            s[SCALAR_SLICE_FINGER_SLOPE], np.zeros(5, dtype=np.float32), atol=1e-4
        )
        np.testing.assert_allclose(
            s[SCALAR_SLICE_FINGER_SPEED], np.zeros(5, dtype=np.float32), atol=1e-4
        )

    def test_per_finger_slope_picks_up_transition(self):
        # Only the index finger moves; others stay static.
        start = {"thumb": 0.50, "index": 0.20, "middle": 0.50, "ring": 0.50, "little": 0.50}
        end = {"thumb": 0.50, "index": 0.80, "middle": 0.50, "ring": 0.50, "little": 0.50}
        window = _transition_pose(start, end)
        s = compute_window_scalars(window, window_sec=1.0)

        index_slope = s[SCALAR_SLICE_FINGER_SLOPE][FINGER_ORDER.index("index")]
        thumb_slope = s[SCALAR_SLICE_FINGER_SLOPE][FINGER_ORDER.index("thumb")]
        self.assertGreater(float(index_slope), 0.3, f"index slope too small: {index_slope}")
        self.assertLess(abs(float(thumb_slope)), 0.05, f"thumb slope not ~0: {thumb_slope}")

    def test_compute_window_scalars_batch_matches_single(self):
        w1 = _pose_from_levels({"thumb": 0.10, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10})
        w2 = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        batch = np.stack([w1, w2], axis=0)
        s_batch = compute_window_scalars_batch(batch, [self.cal, self.cal], window_sec=1.0)
        s1 = compute_window_scalars(w1, window_sec=1.0)
        s2 = compute_window_scalars(w2, window_sec=1.0)
        self.assertEqual(s_batch.shape, (2, NUM_SCALAR_TARGETS))
        np.testing.assert_allclose(s_batch[0], s1, atol=1e-6)
        np.testing.assert_allclose(s_batch[1], s2, atol=1e-6)

    def test_compute_intent_state_batch_endpoint_delta(self):
        w = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        state = compute_intent_state_batch(w[None, :, :], [self.cal])
        self.assertEqual(state.shape, (1, NUM_INTENT_STATE_TARGETS))
        self.assertGreater(float(state[0, 1]), 0.45)
        self.assertGreater(float(state[0, 2]), 0.45)
        decoded = labeler_from_intent_state_batch(state)
        self.assertEqual(decoded["MOTION"][0], FACTOR2IDX["MOTION"]["flex"])
        self.assertEqual(decoded["ACTIVITY"][0], FACTOR2IDX["ACTIVITY"]["moving"])


class LabelerFromScalarsRoundTripTests(unittest.TestCase):
    """The 18-D scalar labeler remains the legacy_v7 diagnostic path."""

    def setUp(self):
        self.cal = _identity_calibration()

    def _round_trip(self, window: np.ndarray):
        finger = per_finger_flexion(window)
        gt = legacy_factors_from_finger_trajectory(finger, window_sec=1.0)
        scalars = compute_window_scalars(window, window_sec=1.0)
        via_scalars = labeler_from_scalars(scalars)
        return gt, via_scalars

    def _assert_legacy_equal(self, a, b):
        self.assertEqual(a.handshape, b.handshape)
        self.assertEqual(a.fingers, b.fingers)
        self.assertEqual(a.motion, b.motion)
        self.assertEqual(a.speed, b.speed)

    def test_open_static(self):
        window = _pose_from_levels(
            {"thumb": 0.10, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10}
        )
        gt, via = self._round_trip(window)
        self._assert_legacy_equal(gt, via)
        self.assertEqual(via.handshape, FACTOR2IDX["HANDSHAPE"]["open"])

    def test_grasp_static(self):
        window = _pose_from_levels(
            {"thumb": 0.70, "index": 0.70, "middle": 0.70, "ring": 0.70, "little": 0.70}
        )
        gt, via = self._round_trip(window)
        self._assert_legacy_equal(gt, via)
        self.assertEqual(via.handshape, FACTOR2IDX["HANDSHAPE"]["grasp"])

    def test_flex_transition(self):
        window = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        gt, via = self._round_trip(window)
        self._assert_legacy_equal(gt, via)
        self.assertEqual(via.motion, FACTOR2IDX["MOTION"]["flex"])
        self.assertEqual(via.speed, FACTOR2IDX["SPEED"]["fast"])

    def test_extend_transition(self):
        window = _transition_pose(
            {"thumb": 0.85, "index": 0.85, "middle": 0.85, "ring": 0.85, "little": 0.85},
            {"thumb": 0.15, "index": 0.15, "middle": 0.15, "ring": 0.15, "little": 0.15},
        )
        gt, via = self._round_trip(window)
        self._assert_legacy_equal(gt, via)
        self.assertEqual(via.motion, FACTOR2IDX["MOTION"]["extend"])

    def test_batch_round_trip(self):
        w_open = _pose_from_levels(
            {"thumb": 0.05, "index": 0.05, "middle": 0.05, "ring": 0.05, "little": 0.05}
        )
        w_grasp = _pose_from_levels(
            {"thumb": 0.70, "index": 0.70, "middle": 0.70, "ring": 0.70, "little": 0.70}
        )
        w_trans = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        batch = np.stack([w_open, w_grasp, w_trans], axis=0)
        finger = np.stack([per_finger_flexion(w) for w in batch], axis=0)
        from data.label_generator import legacy_labeler_from_finger_trajectory_batch
        gt = legacy_labeler_from_finger_trajectory_batch(finger, window_sec=1.0)
        scalars = compute_window_scalars_batch(
            batch, [self.cal, self.cal, self.cal], window_sec=1.0
        )
        via = labeler_from_scalars_batch(scalars)
        for key in LEGACY_PROGRAM_KEYS:
            np.testing.assert_array_equal(gt[key], via[key])

    def test_labeler_from_scalars_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            labeler_from_scalars(np.zeros(7, dtype=np.float32))
        with self.assertRaises(ValueError):
            labeler_from_scalars_batch(np.zeros((2, 7), dtype=np.float32))


class SoftLabelTests(unittest.TestCase):
    """The v6.5 soft labels must: (a) sum to 1, (b) argmax = hard label,
    (c) soften smoothly across decision boundaries so boundary windows
    stop dominating the gradient."""

    def setUp(self):
        self.cal = _identity_calibration()

    # ---- single-factor soft labels ------------------------------------

    def test_handshape_soft_label_peaks_match_hard_labels(self):
        # Open: low mean, low min.
        p_open = handshape_soft_label(np.array([0.05, 0.10, 0.10, 0.10, 0.10]), temperature=0.08)
        self.assertAlmostEqual(float(p_open.sum()), 1.0, places=5)
        self.assertEqual(int(p_open.argmax()), FACTOR2IDX["HANDSHAPE"]["open"])
        # Grasp: high min and high mean.
        p_grasp = handshape_soft_label(np.array([0.70, 0.72, 0.75, 0.73, 0.71]), temperature=0.08)
        self.assertEqual(int(p_grasp.argmax()), FACTOR2IDX["HANDSHAPE"]["grasp"])
        # Flat: neither rule satisfied.
        p_flat = handshape_soft_label(np.array([0.38, 0.40, 0.45, 0.42, 0.41]), temperature=0.08)
        self.assertEqual(int(p_flat.argmax()), FACTOR2IDX["HANDSHAPE"]["flat"])

    def test_fingers_soft_label_peaks_match_hard_labels(self):
        # "all": high mean, low spread.
        p_all = fingers_soft_label(np.array([0.65, 0.66, 0.64, 0.66, 0.65]), temperature=0.08)
        self.assertAlmostEqual(float(p_all.sum()), 1.0, places=5)
        self.assertEqual(int(p_all.argmax()), FACTOR2IDX["FINGERS"]["all"])
        # "partial": high spread.
        p_partial = fingers_soft_label(np.array([0.20, 0.80, 0.20, 0.80, 0.20]), temperature=0.08)
        self.assertEqual(int(p_partial.argmax()), FACTOR2IDX["FINGERS"]["partial"])

    def test_motion_soft_label_peaks_match_hard_labels(self):
        p_hold = motion_soft_label(0.0, temperature=0.04)
        self.assertEqual(int(p_hold.argmax()), FACTOR2IDX["MOTION"]["hold"])
        p_flex = motion_soft_label(+0.30, temperature=0.04)
        self.assertEqual(int(p_flex.argmax()), FACTOR2IDX["MOTION"]["flex"])
        p_extend = motion_soft_label(-0.30, temperature=0.04)
        self.assertEqual(int(p_extend.argmax()), FACTOR2IDX["MOTION"]["extend"])

    def test_speed_soft_label_peaks_match_hard_labels(self):
        p_slow = speed_soft_label(0.02, temperature=0.06)
        self.assertEqual(int(p_slow.argmax()), FACTOR2IDX["SPEED"]["slow"])
        p_fast = speed_soft_label(0.50, temperature=0.06)
        self.assertEqual(int(p_fast.argmax()), FACTOR2IDX["SPEED"]["fast"])

    def test_activity_soft_label_peaks_match_hard_labels(self):
        p_stable = activity_soft_label(0.02, temperature=0.05)
        self.assertEqual(int(p_stable.argmax()), FACTOR2IDX["ACTIVITY"]["stable"])
        p_moving = activity_soft_label(0.30, temperature=0.05)
        self.assertEqual(int(p_moving.argmax()), FACTOR2IDX["ACTIVITY"]["moving"])

    def test_motion_delta_soft_label_peaks_match_hard_labels(self):
        p_hold = motion_delta_soft_label(0.0, temperature=0.05)
        self.assertEqual(int(p_hold.argmax()), FACTOR2IDX["MOTION"]["hold"])
        p_flex = motion_delta_soft_label(+0.30, temperature=0.05)
        self.assertEqual(int(p_flex.argmax()), FACTOR2IDX["MOTION"]["flex"])
        p_extend = motion_delta_soft_label(-0.30, temperature=0.05)
        self.assertEqual(int(p_extend.argmax()), FACTOR2IDX["MOTION"]["extend"])

    def test_soft_labels_are_smoother_near_boundaries(self):
        """A window straight on the MOTION.hold boundary should have
        visible probability mass on neighboring classes; one far away
        should not. This is the whole point of soft labels — the
        gradient at the boundary must pull toward the right side rather
        than snap to a wrong hard label."""
        on_boundary = motion_soft_label(LABEL_THRESHOLDS["mo_hold_abs_vel_max"], temperature=0.04)
        far = motion_soft_label(0.50, temperature=0.04)  # clearly "flex"
        self.assertGreater(float(on_boundary.max()), 1.0 / 3.0 + 0.05)
        self.assertLess(float(on_boundary.max()), 0.95)  # NOT near-hard
        self.assertGreater(float(far.max()), 0.95)        # far point IS near-hard

    def test_soft_labels_wrong_length_median_finger(self):
        with self.assertRaises(ValueError):
            handshape_soft_label(np.zeros(3, dtype=np.float32))
        with self.assertRaises(ValueError):
            fingers_soft_label(np.zeros(3, dtype=np.float32))

    # ---- batched soft labels ------------------------------------------

    def test_soft_labels_batch_shapes_and_consistency(self):
        pose_open = _pose_from_levels(
            {"thumb": 0.05, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10}
        )
        pose_grasp = _pose_from_levels(
            {"thumb": 0.70, "index": 0.72, "middle": 0.75, "ring": 0.73, "little": 0.71}
        )
        pose_flex_high = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        batch = np.stack([pose_open, pose_grasp, pose_flex_high], axis=0)
        state = compute_intent_state_batch(batch, [self.cal] * 3)
        soft = robust_soft_labels_batch(state)
        hard = labeler_from_intent_state_batch(state)

        for key in PROGRAM_KEYS:
            self.assertEqual(soft[key].shape, (3, len(VOCAB[key])))
            # Probabilities sum to 1.
            np.testing.assert_allclose(soft[key].sum(axis=1), np.ones(3), atol=1e-5)
            # Argmax of the soft label agrees with the hard labeler.
            np.testing.assert_array_equal(soft[key].argmax(axis=1), hard[key])

    def test_soft_labels_batch_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            robust_soft_labels_batch(np.zeros((2, 7), dtype=np.float32))


class LabelerFromPoseTests(unittest.TestCase):
    """v7's primary pose diagnostic path: labeler applied to normalized
    predicted pose must match the hard labeler applied to the same pose
    through the scalar-derivation route."""

    def setUp(self):
        self.cal = _identity_calibration()

    def test_labeler_from_pose_matches_labeler_from_intent_state(self):
        w_open = _pose_from_levels(
            {"thumb": 0.05, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10}
        )
        w_grasp = _pose_from_levels(
            {"thumb": 0.70, "index": 0.72, "middle": 0.75, "ring": 0.73, "little": 0.71}
        )
        w_trans = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        batch = np.stack([w_open, w_grasp, w_trans], axis=0)
        state = compute_intent_state_batch(batch, [self.cal] * 3)
        via_state = labeler_from_intent_state_batch(state)
        # labeler_from_pose_batch expects pose already in [0,1] — batch is already normalized.
        via_pose = labeler_from_pose_batch(batch, window_sec=1.0)
        for key in PROGRAM_KEYS:
            np.testing.assert_array_equal(via_state[key], via_pose[key])

    def test_threshold_override_affects_all_decoders_consistently(self):
        window = _transition_pose(
            {"thumb": 0.20, "index": 0.20, "middle": 0.20, "ring": 0.20, "little": 0.20},
            {"thumb": 0.80, "index": 0.80, "middle": 0.80, "ring": 0.80, "little": 0.80},
        )
        batch = window[None, :, :]
        state = compute_intent_state_batch(batch, [self.cal])
        thresholds = resolve_label_thresholds({"thresholds": {"activity_move_min": 10.0, "motion_delta_hold_max": 10.0}})
        soft = robust_soft_labels_batch(state, thresholds=thresholds)
        via_state = labeler_from_intent_state_batch(state, thresholds=thresholds)
        via_pose = labeler_from_pose_batch(batch, window_sec=1.0, thresholds=thresholds)
        finger = per_finger_flexion(window)[None, :, :]
        via_finger = labeler_from_finger_trajectory_batch(finger, window_sec=1.0, thresholds=thresholds)
        for key in PROGRAM_KEYS:
            np.testing.assert_array_equal(via_state[key], via_pose[key])
            np.testing.assert_array_equal(via_state[key], via_finger[key])
            np.testing.assert_array_equal(soft[key].argmax(axis=1), via_state[key])
        self.assertEqual(via_state["ACTIVITY"][0], FACTOR2IDX["ACTIVITY"]["stable"])
        self.assertEqual(via_state["MOTION"][0], FACTOR2IDX["MOTION"]["hold"])

    def test_finger_trajectory_single_matches_pose_labeler(self):
        window = _transition_pose(
            {"thumb": 0.80, "index": 0.70, "middle": 0.70, "ring": 0.70, "little": 0.70},
            {"thumb": 0.20, "index": 0.10, "middle": 0.10, "ring": 0.10, "little": 0.10},
        )
        finger = per_finger_flexion(window)
        from_fingers = factors_from_finger_trajectory(finger, window_sec=1.0)
        from_pose = derive_factors_from_normalized(window, window_sec=1.0)
        self.assertEqual(from_fingers.to_dict(), from_pose.to_dict())

    def test_labeler_from_pose_wrong_shape(self):
        with self.assertRaises(ValueError):
            labeler_from_pose_batch(np.zeros((2, 30, 7), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
