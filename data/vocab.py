"""Program vocabulary for pose-grounded EMG intent tasks.

`hier_intent_v1` is the current paper-facing schema. It predicts consistent
hierarchical pose-grounded intent factors plus metric embeddings for few-shot
prototype calibration. The old primitive_v2 and v7 SPEED paths remain
available for diagnostics and ablations.

A primary program string looks like:
    "HANDSHAPE=grasp; FINGERS=all; MOTION=flex; ACTIVITY=moving"
"""
from typing import Dict, List

ROBUST_V1_VOCAB: Dict[str, List[str]] = {
    "HANDSHAPE": ["open", "grasp", "flat"],
    "FINGERS":   ["all", "partial"],
    "MOTION":    ["extend", "flex", "hold"],
    "ACTIVITY":  ["stable", "moving"],
}

LEGACY_V7_VOCAB: Dict[str, List[str]] = {
    "HANDSHAPE": ["open", "grasp", "flat"],
    "FINGERS":   ["all", "partial"],
    "MOTION":    ["extend", "flex", "hold"],
    "SPEED":     ["slow", "fast"],
}

# Keep SPEED in VOCAB so legacy utilities/tests can still index it, while
# PROGRAM_KEYS identifies the current primary task.
VOCAB: Dict[str, List[str]] = {**ROBUST_V1_VOCAB, "SPEED": LEGACY_V7_VOCAB["SPEED"]}

PROGRAM_KEYS: List[str] = ["HANDSHAPE", "FINGERS", "MOTION", "ACTIVITY"]
LEGACY_PROGRAM_KEYS: List[str] = ["HANDSHAPE", "FINGERS", "MOTION", "SPEED"]
PRIMARY_SCHEMA: str = "program_intent_v5"
POSE_FACTOR_SCHEMA: str = "hier_intent_v1"
PRIMITIVE_SCHEMA: str = "primitive_v2"
ROBUST_SCHEMA: str = "robust_v1"
LEGACY_SCHEMA: str = "legacy_v7"

# value → integer index (for classification / labeler output)
FACTOR2IDX: Dict[str, Dict[str, int]] = {
    key: {val: i for i, val in enumerate(vals)}
    for key, vals in VOCAB.items()
}

# integer index → value (for decoding predictions)
IDX2FACTOR: Dict[str, Dict[int, str]] = {
    key: {i: val for i, val in enumerate(vals)}
    for key, vals in VOCAB.items()
}
