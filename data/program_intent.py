"""Semantic program-intent labels for emg2pose stages.

`program_intent_v5` is a session-level metadata + pose-token task.  It keeps exact
stage identity for seen/few-shot evaluation, but adds a curated factorized
program ontology and a train-only pose action-token vocabulary.  The older
pose-derived HANDSHAPE/MOTION factors remain diagnostics only.
"""

from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


PROGRAM_FAMILIES: List[str] = [
    "finger_articulation",
    "thumb_gesture",
    "grasp_manipulation",
    "wrist_hand_motion",
    "symbolic_handshape",
    "object_adl",
    "two_hand_interaction",
    "freeform_unconstrained",
]

PROGRAM_PRIMITIVES: List[str] = [
    "count",
    "pinch",
    "thumb_swipe",
    "thumb_rotate",
    "wiggle_spread",
    "symbolic_shape",
    "point_snap",
    "grasp",
    "fist_grab",
    "flick",
    "punch",
    "poke",
    "draw",
    "close_far",
    "wrist_motion",
    "throwing",
    "freeform",
]

# Backward-compatible name used by the existing dataloader/trainer code.  In
# v2, "tags" are the curated primitive labels above, not the old loose tag set.
PROGRAM_TAGS: List[str] = PROGRAM_PRIMITIVES

HAND_CONTEXTS: List[str] = [
    "one_hand",
    "two_hand",
    "hand_over_hand",
    "whole_hand",
    "finger_level",
]

MOTION_STYLES: List[str] = [
    "static_pose",
    "finger_sequence",
    "repetitive",
    "manipulation",
    "ballistic",
    "freeform",
]

OBJECT_CONTEXTS: List[str] = [
    "none",
    "object_adl",
    "game_object",
    "door_object",
]

MOVING_HANDS: List[str] = ["left", "right", "both"]

# Compact pose/finger descriptor emitted per program clip for the v4
# pose-program teacher.  Layout:
# finger mean/std/min/max/early/late/delta/median (8 * 5), aggregate finger
# stats (6), pose mean/std/min/max over 20 joints (4 * 20).
PROGRAM_POSE_FEATURE_DIM: int = 126

# v5 pose-token teacher/student interface.  Action tokens are learned from
# train-split pose windows only; these names are stable labels for reporting.
# The repaired v5 default uses a coarser vocabulary than the original 48-token
# run because hard 48-way token CE did not transfer from pose to EMG.
PROGRAM_ACTION_TOKEN_COUNT: int = 24
PROGRAM_ACTION_FEATURE_DIM: int = 94
PROGRAM_ACTION_TOKEN_NAMES: List[str] = [
    f"pose_action_{i:02d}" for i in range(PROGRAM_ACTION_TOKEN_COUNT)
]

STAGE_TO_FAMILY: Dict[str, str] = {
    "AllFingerPinchesThumbSwipeThumbRotate": "thumb_gesture",
    "CoffeePanicPete": "object_adl",
    "CountingUpDownFaceSideAway": "finger_articulation",
    "CountingUpDownFingerWigglingSpreading": "finger_articulation",
    "DoorknobFingerGraspFistGrab": "grasp_manipulation",
    "FastPongFronthandBackhandThrowing": "wrist_hand_motion",
    "FingerAbductionSeries": "finger_articulation",
    "FingerFreeform": "freeform_unconstrained",
    "FingerPinchesSingleFingerPinchesMultiple": "finger_articulation",
    "FingerTouchPalmClapmrburns": "symbolic_handshape",
    "FingerWigglingSpreading": "finger_articulation",
    "GraspPunchCloseFar": "grasp_manipulation",
    "HandClawGraspFlicks": "grasp_manipulation",
    "HandDeskSeparateClaspedChest": "two_hand_interaction",
    "HandOverHandAllFingerPinchesThumbSwipeThumbRotate": "two_hand_interaction",
    "HandOverHandCountingUpDownFingerWigglingSpreading": "two_hand_interaction",
    "HookEmHornsOKScissors": "symbolic_handshape",
    "IndexPinchesMiddlePinchesThumbswipes": "thumb_gesture",
    "IndividualFingerPointingSnap": "symbolic_handshape",
    "OneHandedFreeStyle": "freeform_unconstrained",
    "PlayBlocksChess": "object_adl",
    "PokeDrawPinchRotateclosefar": "object_adl",
    "PokePinchCloseFar": "grasp_manipulation",
    "ShakaVulcanPeace": "symbolic_handshape",
    "ThumbsSwipesWholeHand": "thumb_gesture",
    "ThumbsUpDownThumbRotationsCWCCWP": "thumb_gesture",
    "TwoHandedFreeStyle": "freeform_unconstrained",
    "WristFlexionAbduction": "wrist_hand_motion",
    "unconstrained": "freeform_unconstrained",
}

STAGE_TO_PRIMITIVES: Dict[str, List[str]] = {
    "AllFingerPinchesThumbSwipeThumbRotate": ["pinch", "thumb_swipe", "thumb_rotate"],
    "CoffeePanicPete": ["grasp"],
    "CountingUpDownFaceSideAway": ["count"],
    "CountingUpDownFingerWigglingSpreading": ["count", "wiggle_spread"],
    "DoorknobFingerGraspFistGrab": ["grasp", "fist_grab"],
    "FastPongFronthandBackhandThrowing": ["wrist_motion", "throwing"],
    "FingerAbductionSeries": ["wiggle_spread"],
    "FingerFreeform": ["freeform"],
    "FingerPinchesSingleFingerPinchesMultiple": ["pinch"],
    "FingerTouchPalmClapmrburns": ["symbolic_shape"],
    "FingerWigglingSpreading": ["wiggle_spread"],
    "GraspPunchCloseFar": ["grasp", "punch", "close_far"],
    "HandClawGraspFlicks": ["grasp", "flick"],
    "HandDeskSeparateClaspedChest": ["freeform"],
    "HandOverHandAllFingerPinchesThumbSwipeThumbRotate": ["pinch", "thumb_swipe", "thumb_rotate"],
    "HandOverHandCountingUpDownFingerWigglingSpreading": ["count", "wiggle_spread"],
    "HookEmHornsOKScissors": ["symbolic_shape"],
    "IndexPinchesMiddlePinchesThumbswipes": ["pinch", "thumb_swipe"],
    "IndividualFingerPointingSnap": ["point_snap", "symbolic_shape"],
    "OneHandedFreeStyle": ["freeform"],
    "PlayBlocksChess": ["pinch", "grasp"],
    "PokeDrawPinchRotateclosefar": ["poke", "draw", "pinch", "close_far"],
    "PokePinchCloseFar": ["poke", "pinch", "close_far"],
    "ShakaVulcanPeace": ["symbolic_shape"],
    "ThumbsSwipesWholeHand": ["thumb_swipe"],
    "ThumbsUpDownThumbRotationsCWCCWP": ["thumb_rotate", "symbolic_shape"],
    "TwoHandedFreeStyle": ["freeform"],
    "WristFlexionAbduction": ["wrist_motion"],
    "unconstrained": ["freeform"],
}

STAGE_TO_TAGS: Dict[str, List[str]] = STAGE_TO_PRIMITIVES

STAGE_TO_HAND_CONTEXT: Dict[str, str] = {
    "AllFingerPinchesThumbSwipeThumbRotate": "finger_level",
    "CoffeePanicPete": "whole_hand",
    "CountingUpDownFaceSideAway": "finger_level",
    "CountingUpDownFingerWigglingSpreading": "finger_level",
    "DoorknobFingerGraspFistGrab": "whole_hand",
    "FastPongFronthandBackhandThrowing": "whole_hand",
    "FingerAbductionSeries": "finger_level",
    "FingerFreeform": "finger_level",
    "FingerPinchesSingleFingerPinchesMultiple": "finger_level",
    "FingerTouchPalmClapmrburns": "finger_level",
    "FingerWigglingSpreading": "finger_level",
    "GraspPunchCloseFar": "whole_hand",
    "HandClawGraspFlicks": "whole_hand",
    "HandDeskSeparateClaspedChest": "two_hand",
    "HandOverHandAllFingerPinchesThumbSwipeThumbRotate": "hand_over_hand",
    "HandOverHandCountingUpDownFingerWigglingSpreading": "hand_over_hand",
    "HookEmHornsOKScissors": "finger_level",
    "IndexPinchesMiddlePinchesThumbswipes": "finger_level",
    "IndividualFingerPointingSnap": "finger_level",
    "OneHandedFreeStyle": "one_hand",
    "PlayBlocksChess": "one_hand",
    "PokeDrawPinchRotateclosefar": "finger_level",
    "PokePinchCloseFar": "finger_level",
    "ShakaVulcanPeace": "finger_level",
    "ThumbsSwipesWholeHand": "whole_hand",
    "ThumbsUpDownThumbRotationsCWCCWP": "finger_level",
    "TwoHandedFreeStyle": "two_hand",
    "WristFlexionAbduction": "whole_hand",
    "unconstrained": "one_hand",
}

STAGE_TO_MOTION_STYLE: Dict[str, str] = {
    "AllFingerPinchesThumbSwipeThumbRotate": "finger_sequence",
    "CoffeePanicPete": "manipulation",
    "CountingUpDownFaceSideAway": "finger_sequence",
    "CountingUpDownFingerWigglingSpreading": "finger_sequence",
    "DoorknobFingerGraspFistGrab": "manipulation",
    "FastPongFronthandBackhandThrowing": "ballistic",
    "FingerAbductionSeries": "repetitive",
    "FingerFreeform": "freeform",
    "FingerPinchesSingleFingerPinchesMultiple": "finger_sequence",
    "FingerTouchPalmClapmrburns": "static_pose",
    "FingerWigglingSpreading": "repetitive",
    "GraspPunchCloseFar": "ballistic",
    "HandClawGraspFlicks": "ballistic",
    "HandDeskSeparateClaspedChest": "static_pose",
    "HandOverHandAllFingerPinchesThumbSwipeThumbRotate": "finger_sequence",
    "HandOverHandCountingUpDownFingerWigglingSpreading": "finger_sequence",
    "HookEmHornsOKScissors": "static_pose",
    "IndexPinchesMiddlePinchesThumbswipes": "finger_sequence",
    "IndividualFingerPointingSnap": "static_pose",
    "OneHandedFreeStyle": "freeform",
    "PlayBlocksChess": "manipulation",
    "PokeDrawPinchRotateclosefar": "manipulation",
    "PokePinchCloseFar": "manipulation",
    "ShakaVulcanPeace": "static_pose",
    "ThumbsSwipesWholeHand": "repetitive",
    "ThumbsUpDownThumbRotationsCWCCWP": "repetitive",
    "TwoHandedFreeStyle": "freeform",
    "WristFlexionAbduction": "repetitive",
    "unconstrained": "freeform",
}

STAGE_TO_OBJECT_CONTEXT: Dict[str, str] = {
    stage: "none" for stage in STAGE_TO_FAMILY
}
STAGE_TO_OBJECT_CONTEXT.update({
    "CoffeePanicPete": "object_adl",
    "DoorknobFingerGraspFistGrab": "door_object",
    "PlayBlocksChess": "game_object",
})

STAGE_NAMES: List[str] = sorted(STAGE_TO_FAMILY)
FAMILY2IDX: Dict[str, int] = {v: i for i, v in enumerate(PROGRAM_FAMILIES)}
IDX2FAMILY: Dict[int, str] = {i: v for v, i in FAMILY2IDX.items()}
TAG2IDX: Dict[str, int] = {v: i for i, v in enumerate(PROGRAM_TAGS)}
IDX2TAG: Dict[int, str] = {i: v for v, i in TAG2IDX.items()}
PRIMITIVE2IDX: Dict[str, int] = TAG2IDX
IDX2PRIMITIVE: Dict[int, str] = IDX2TAG
HAND_CONTEXT2IDX: Dict[str, int] = {v: i for i, v in enumerate(HAND_CONTEXTS)}
IDX2HAND_CONTEXT: Dict[int, str] = {i: v for v, i in HAND_CONTEXT2IDX.items()}
MOTION_STYLE2IDX: Dict[str, int] = {v: i for i, v in enumerate(MOTION_STYLES)}
IDX2MOTION_STYLE: Dict[int, str] = {i: v for v, i in MOTION_STYLE2IDX.items()}
OBJECT_CONTEXT2IDX: Dict[str, int] = {v: i for i, v in enumerate(OBJECT_CONTEXTS)}
IDX2OBJECT_CONTEXT: Dict[int, str] = {i: v for v, i in OBJECT_CONTEXT2IDX.items()}
MOVING_HAND2IDX: Dict[str, int] = {v: i for i, v in enumerate(MOVING_HANDS)}
IDX2MOVING_HAND: Dict[int, str] = {i: v for v, i in MOVING_HAND2IDX.items()}
STAGE2IDX: Dict[str, int] = {v: i for i, v in enumerate(STAGE_NAMES)}
IDX2STAGE: Dict[int, str] = {i: v for v, i in STAGE2IDX.items()}


def _session_id(row: Mapping[str, str]) -> str:
    sid = (row.get("filename") or row.get("session") or "").strip()
    if sid.endswith((".h5", ".hdf5")):
        sid = os.path.splitext(sid)[0]
    return sid


def _split_from_row(row: Mapping[str, str]) -> str:
    hu = str(row.get("held_out_user", "")).strip().lower() == "true"
    hs = str(row.get("held_out_stage", "")).strip().lower() == "true"
    if hu and hs:
        return "held_out_user_stage"
    if hu:
        return "held_out_user"
    if hs:
        return "held_out_stage"
    return "train"


def load_metadata_rows(metadata_path: str) -> List[Dict[str, str]]:
    with open(metadata_path, newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    for row in rows:
        row["session_id"] = _session_id(row)
        row["program_split"] = _split_from_row(row)
    return rows


def validate_stage_mapping(stages: Optional[Iterable[str]] = None) -> None:
    stages_set = set(stages if stages is not None else STAGE_NAMES)
    missing_family = sorted(stages_set - set(STAGE_TO_FAMILY))
    missing_tags = sorted(stages_set - set(STAGE_TO_TAGS))
    missing_hand_context = sorted(stages_set - set(STAGE_TO_HAND_CONTEXT))
    missing_motion_style = sorted(stages_set - set(STAGE_TO_MOTION_STYLE))
    missing_object_context = sorted(stages_set - set(STAGE_TO_OBJECT_CONTEXT))
    bad_family = sorted(s for s, f in STAGE_TO_FAMILY.items() if f not in FAMILY2IDX)
    bad_tags = sorted(
        s for s, tags in STAGE_TO_TAGS.items()
        if not tags or any(t not in TAG2IDX for t in tags)
    )
    bad_hand_context = sorted(s for s, v in STAGE_TO_HAND_CONTEXT.items() if v not in HAND_CONTEXT2IDX)
    bad_motion_style = sorted(s for s, v in STAGE_TO_MOTION_STYLE.items() if v not in MOTION_STYLE2IDX)
    bad_object_context = sorted(s for s, v in STAGE_TO_OBJECT_CONTEXT.items() if v not in OBJECT_CONTEXT2IDX)
    if (
        missing_family or missing_tags or missing_hand_context or missing_motion_style or missing_object_context
        or bad_family or bad_tags or bad_hand_context or bad_motion_style or bad_object_context
    ):
        raise ValueError(
            "Invalid program-intent stage mapping: "
            f"missing_family={missing_family}, missing_tags={missing_tags}, "
            f"missing_hand_context={missing_hand_context}, "
            f"missing_motion_style={missing_motion_style}, "
            f"missing_object_context={missing_object_context}, "
            f"bad_family={bad_family}, bad_tags={bad_tags}, "
            f"bad_hand_context={bad_hand_context}, "
            f"bad_motion_style={bad_motion_style}, "
            f"bad_object_context={bad_object_context}"
        )


def train_seen_stages_from_rows(rows: Sequence[Mapping[str, str]]) -> List[str]:
    seen = {
        str(r.get("stage", ""))
        for r in rows
        if str(r.get("program_split", _split_from_row(r))) == "train"
    }
    return sorted(s for s in seen if s in STAGE2IDX)


def stage_seen_mask(train_seen_stages: Sequence[str]) -> np.ndarray:
    mask = np.zeros((len(STAGE_NAMES),), dtype=bool)
    for stage in train_seen_stages:
        if stage in STAGE2IDX:
            mask[STAGE2IDX[stage]] = True
    return mask


def tag_support_mask(train_seen_stages: Sequence[str]) -> np.ndarray:
    mask = np.zeros((len(PROGRAM_TAGS),), dtype=bool)
    for stage in train_seen_stages:
        for tag in STAGE_TO_TAGS.get(stage, []):
            mask[TAG2IDX[tag]] = True
    return mask


def encode_tags(stage: str) -> np.ndarray:
    if stage not in STAGE_TO_TAGS:
        raise KeyError(f"Unmapped emg2pose stage: {stage}")
    y = np.zeros((len(PROGRAM_TAGS),), dtype=np.float32)
    for tag in STAGE_TO_TAGS[stage]:
        y[TAG2IDX[tag]] = 1.0
    return y


def stage_semantic_matrix() -> np.ndarray:
    """Return deterministic v2 stage descriptors.

    This gives the model an explicit semantic geometry for exact stages.  It is
    not text/LLM-derived at runtime; it is the curated program-intent ontology in
    numeric form, so unseen-stage prototypes can exist before support examples.
    """
    rows = []
    for stage in STAGE_NAMES:
        family = np.zeros((len(PROGRAM_FAMILIES),), dtype=np.float32)
        family[FAMILY2IDX[STAGE_TO_FAMILY[stage]]] = 1.0
        hand_context = np.zeros((len(HAND_CONTEXTS),), dtype=np.float32)
        hand_context[HAND_CONTEXT2IDX[STAGE_TO_HAND_CONTEXT[stage]]] = 1.0
        motion_style = np.zeros((len(MOTION_STYLES),), dtype=np.float32)
        motion_style[MOTION_STYLE2IDX[STAGE_TO_MOTION_STYLE[stage]]] = 1.0
        object_context = np.zeros((len(OBJECT_CONTEXTS),), dtype=np.float32)
        object_context[OBJECT_CONTEXT2IDX[STAGE_TO_OBJECT_CONTEXT[stage]]] = 1.0
        rows.append(np.concatenate([family, encode_tags(stage), hand_context, motion_style, object_context], axis=0))
    mat = np.stack(rows, axis=0).astype(np.float32)
    scale = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
    return mat / scale


def encode_moving_hand(value: str) -> int:
    key = str(value or "both").strip().lower()
    return MOVING_HAND2IDX.get(key, MOVING_HAND2IDX["both"])


def encode_program_label(
    stage: str,
    moving_hand: str = "both",
    train_seen_stages: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    if stage not in STAGE_TO_FAMILY:
        raise KeyError(f"Unmapped emg2pose stage: {stage}")
    seen_set = set(train_seen_stages or [])
    stage_idx = STAGE2IDX[stage]
    return {
        "program_family_label": FAMILY2IDX[STAGE_TO_FAMILY[stage]],
        "program_tag_multi": encode_tags(stage),
        "program_primitive_multi": encode_tags(stage),
        "hand_context_label": HAND_CONTEXT2IDX[STAGE_TO_HAND_CONTEXT[stage]],
        "motion_style_label": MOTION_STYLE2IDX[STAGE_TO_MOTION_STYLE[stage]],
        "object_context_label": OBJECT_CONTEXT2IDX[STAGE_TO_OBJECT_CONTEXT[stage]],
        "moving_hand_label": encode_moving_hand(moving_hand),
        "program_stage_label": stage_idx,
        "program_stage_seen": bool(stage in seen_set) if train_seen_stages is not None else True,
    }


def session_program_map(metadata_path: str) -> Dict[str, Dict[str, object]]:
    rows = load_metadata_rows(metadata_path)
    train_seen = train_seen_stages_from_rows(rows)
    out: Dict[str, Dict[str, object]] = {}
    for row in rows:
        sid = row.get("session_id", "")
        stage = str(row.get("stage", "unknown"))
        if not sid:
            continue
        item = encode_program_label(stage, row.get("moving_hand", "both"), train_seen)
        item.update({
            "stage": stage,
            "moving_hand": row.get("moving_hand", "both"),
            "program_split": row.get("program_split", _split_from_row(row)),
        })
        out[sid] = item
    return out


def audit_program_metadata(metadata_path: str) -> Dict[str, object]:
    rows = load_metadata_rows(metadata_path)
    stages = sorted({str(r.get("stage", "")) for r in rows})
    validate_stage_mapping(stages)
    train_seen = train_seen_stages_from_rows(rows)
    unseen = sorted(set(stages) - set(train_seen))
    family_counts = Counter()
    tag_counts = Counter()
    hand_context_counts = Counter()
    motion_style_counts = Counter()
    object_context_counts = Counter()
    split_stage_counts: Dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        stage = str(row.get("stage", ""))
        split = str(row.get("program_split", _split_from_row(row)))
        family_counts[STAGE_TO_FAMILY[stage]] += 1
        tag_counts.update(STAGE_TO_TAGS[stage])
        hand_context_counts[STAGE_TO_HAND_CONTEXT[stage]] += 1
        motion_style_counts[STAGE_TO_MOTION_STYLE[stage]] += 1
        object_context_counts[STAGE_TO_OBJECT_CONTEXT[stage]] += 1
        split_stage_counts[split][stage] += 1
    family_train = Counter(STAGE_TO_FAMILY[s] for s in train_seen)
    missing_train_family = [f for f in PROGRAM_FAMILIES if family_train[f] == 0]
    return {
        "ontology_version": "program_intent_v5",
        "num_rows": len(rows),
        "num_stages": len(stages),
        "train_seen_stage_count": len(train_seen),
        "unseen_stage_count": len(unseen),
        "train_seen_stages": train_seen,
        "unseen_stages": unseen,
        "family_counts": dict(family_counts),
        "tag_counts": dict(tag_counts),
        "primitive_counts": dict(tag_counts),
        "hand_context_counts": dict(hand_context_counts),
        "motion_style_counts": dict(motion_style_counts),
        "object_context_counts": dict(object_context_counts),
        "missing_train_families": missing_train_family,
        "train_stage_mask": stage_seen_mask(train_seen).astype(int).tolist(),
        "primary_tag_mask": tag_support_mask(train_seen).astype(int).tolist(),
        "split_stage_counts": {k: dict(v) for k, v in split_stage_counts.items()},
    }


__all__ = [
    "PROGRAM_FAMILIES",
    "PROGRAM_PRIMITIVES",
    "PROGRAM_TAGS",
    "HAND_CONTEXTS",
    "MOTION_STYLES",
    "OBJECT_CONTEXTS",
    "MOVING_HANDS",
    "PROGRAM_POSE_FEATURE_DIM",
    "PROGRAM_ACTION_TOKEN_COUNT",
    "PROGRAM_ACTION_FEATURE_DIM",
    "PROGRAM_ACTION_TOKEN_NAMES",
    "STAGE_NAMES",
    "FAMILY2IDX",
    "IDX2FAMILY",
    "TAG2IDX",
    "IDX2TAG",
    "PRIMITIVE2IDX",
    "IDX2PRIMITIVE",
    "HAND_CONTEXT2IDX",
    "IDX2HAND_CONTEXT",
    "MOTION_STYLE2IDX",
    "IDX2MOTION_STYLE",
    "OBJECT_CONTEXT2IDX",
    "IDX2OBJECT_CONTEXT",
    "MOVING_HAND2IDX",
    "IDX2MOVING_HAND",
    "STAGE2IDX",
    "IDX2STAGE",
    "STAGE_TO_FAMILY",
    "STAGE_TO_PRIMITIVES",
    "STAGE_TO_TAGS",
    "STAGE_TO_HAND_CONTEXT",
    "STAGE_TO_MOTION_STYLE",
    "STAGE_TO_OBJECT_CONTEXT",
    "validate_stage_mapping",
    "load_metadata_rows",
    "train_seen_stages_from_rows",
    "stage_seen_mask",
    "tag_support_mask",
    "stage_semantic_matrix",
    "encode_program_label",
    "session_program_map",
    "audit_program_metadata",
]
