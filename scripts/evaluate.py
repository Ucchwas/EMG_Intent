"""Evaluate a v7 EMG intent checkpoint on held-out splits.

Loads `EMGIntentModel` (encoder + intent_head) and reports per-split:

  * **Primary F1**: per-factor classifier argmax → macro-F1 (this is the
    inference path v6.5 actually optimizes against). Reported with
    per-class F1 and confusion matrices under `--full-report`.
  * **Labeler-from-scalars F1 (sF1)**: diagnostic — decode factors from
    the aux scalar head via `labeler_from_scalars_batch`. Usually lower
    than classifier F1 because it inherits the threshold-noise ceiling.
    If sF1 > classifier F1, it signals the classifier is underweighted.
  * **Per-scalar MAE**: 18-dim diagnostic on the aux regression head.

Writes `<out>/eval_<split>.json` per split and `<out>/eval_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Mapping, Optional, Set

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.intent_primitives import (
    decode_factors_from_primitives,
)
from data.intent_hierarchy import (
    decode_hierarchical_factors,
    hier_labeler_from_finger_trajectory_batch,
    hier_labeler_from_pose_batch,
)
from data.label_generator import (
    INTENT_INDEX_ACTIVITY_MAG,
    INTENT_INDEX_MEAN_FLEX,
    INTENT_INDEX_MOTION_DELTA,
    INTENT_SLICE_DELTA_FINGER,
    INTENT_SLICE_MEDIAN_FINGER,
    NUM_INTENT_STATE_TARGETS,
    NUM_SCALAR_TARGETS,
    SCALAR_INDEX_MEAN_FLEX,
    SCALAR_INDEX_SLOPE,
    SCALAR_INDEX_SPEED,
    SCALAR_SLICE_FINGER_SLOPE,
    SCALAR_SLICE_FINGER_SPEED,
    SCALAR_SLICE_MEDIAN_FINGER,
    labeler_from_intent_state_batch,
    legacy_labeler_from_finger_trajectory_batch,
    resolve_label_thresholds,
)
from data.vocab import IDX2FACTOR, LEGACY_PROGRAM_KEYS, PROGRAM_KEYS, VOCAB
from models.hierarchical_intent_model import HierarchicalIntentModel
from models.intent_model import EMGIntentModel
from models.primitive_intent_model import PrimitiveEMGIntentModel
from models.sequence_intent_model import SequenceEMGIntentModel


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS":   "fingers_label",
    "MOTION":    "motion_label",
    "ACTIVITY":  "activity_label",
}


def data_cfg_with_labeler(cfg: dict) -> dict:
    data_cfg = dict(cfg["data"])
    labeler_cfg = dict(cfg.get("labeler", {}) or {})
    if "thresholds" in labeler_cfg:
        data_cfg["labeler_thresholds"] = dict(labeler_cfg["thresholds"] or {})
    return data_cfg


# ---------------------------------------------------------------------- metrics

def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    if pred.size == 0:
        return 0.0
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(((pred == c) & (ref == c)).sum())
        fp = int(((pred == c) & (ref != c)).sum())
        fn = int(((pred != c) & (ref == c)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1s.append(0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall))
    return float(sum(f1s) / max(len(f1s), 1))


def _per_class_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for c in range(num_classes):
        tp = int(((pred == c) & (ref == c)).sum())
        fp = int(((pred == c) & (ref != c)).sum())
        fn = int(((pred != c) & (ref == c)).sum())
        if tp + fp + fn == 0:
            out[c] = float("nan")
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        out[c] = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return out


def _confusion(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> List[List[int]]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, r in zip(pred.tolist(), ref.tolist()):
        if 0 <= r < num_classes and 0 <= p < num_classes:
            cm[r, p] += 1
    return cm.tolist()


def _accuracy(pred: np.ndarray, ref: np.ndarray) -> float:
    if pred.size == 0:
        return 0.0
    return float((pred == ref).mean())


# ------------------------------------------------------- scalar-layout helpers

def _scalar_group_labels() -> List[str]:
    labels = [""] * NUM_SCALAR_TARGETS
    labels[SCALAR_INDEX_MEAN_FLEX] = "mean_flex"
    labels[SCALAR_INDEX_SLOPE] = "slope"
    labels[SCALAR_INDEX_SPEED] = "mean_abs_speed"
    finger_names = ("thumb", "index", "middle", "ring", "little")
    for i, name in enumerate(finger_names):
        labels[SCALAR_SLICE_MEDIAN_FINGER.start + i] = f"median_{name}"
        labels[SCALAR_SLICE_FINGER_SLOPE.start + i] = f"slope_{name}"
        labels[SCALAR_SLICE_FINGER_SPEED.start + i] = f"speed_{name}"
    return labels


SCALAR_LABELS: List[str] = _scalar_group_labels()


def _intent_state_labels() -> List[str]:
    labels = [""] * NUM_INTENT_STATE_TARGETS
    labels[INTENT_INDEX_MEAN_FLEX] = "mean_flex"
    labels[INTENT_INDEX_MOTION_DELTA] = "motion_delta"
    labels[INTENT_INDEX_ACTIVITY_MAG] = "activity_mag"
    finger_names = ("thumb", "index", "middle", "ring", "little")
    for i, name in enumerate(finger_names):
        labels[INTENT_SLICE_MEDIAN_FINGER.start + i] = f"median_{name}"
        labels[INTENT_SLICE_DELTA_FINGER.start + i] = f"delta_{name}"
    return labels


INTENT_STATE_LABELS: List[str] = _intent_state_labels()


# --------------------------------------------------------------- checkpoint I/O

def _load_matching_state(module: torch.nn.Module, state_dict: dict, name: str):
    if module is None or state_dict is None:
        return
    current = module.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for key, value in state_dict.items():
        if key in current and tuple(current[key].shape) == tuple(value.shape):
            matched[key] = value
        else:
            skipped.append(key)
    module.load_state_dict(matched, strict=False)
    if skipped:
        print(f"  Warning: skipped {len(skipped)} incompatible {name} parameter(s)")


def load_checkpoint(model: EMGIntentModel, path: str, device: str, use_ema: bool = True) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("model_state"):
        _load_matching_state(model, ckpt["model_state"], "model")
    _load_matching_state(model.encoder, ckpt.get("encoder"), "encoder")
    head_state = ckpt.get("intent_head") or ckpt.get("scalar_head")
    _load_matching_state(getattr(model, "intent_head", None), head_state, "intent_head")
    pose_state = ckpt.get("pose_decoder")
    if pose_state is not None:
        _load_matching_state(model.pose_decoder, pose_state, "pose_decoder")
    finger_state = ckpt.get("finger_trajectory_head")
    if finger_state is not None and hasattr(model, "finger_trajectory_head"):
        _load_matching_state(model.finger_trajectory_head, finger_state, "finger_trajectory_head")

    selected_weight_mode = str(ckpt.get("selected_weight_mode", "ema")).lower()
    ema_state = ckpt.get("ema_state")
    if use_ema and ema_state and selected_weight_mode != "raw":
        param_by_name = dict(model.named_parameters())
        applied = 0
        skipped = 0
        for name, value in ema_state.items():
            if name in param_by_name and tuple(param_by_name[name].shape) == tuple(value.shape):
                param_by_name[name].data.copy_(value.to(device=device, dtype=param_by_name[name].dtype))
                applied += 1
            else:
                skipped += 1
        print(f"  Applied EMA weights ({applied} tensors)")
        if skipped:
            print(f"  Warning: skipped {skipped} incompatible EMA tensor(s)")
    elif use_ema and ema_state and selected_weight_mode == "raw":
        print("  Checkpoint selected raw weights; leaving EMA unapplied")
    return ckpt


# ----------------------------------------------------------------- per-split eval

@torch.no_grad()
def eval_split(
    model: EMGIntentModel,
    loader,
    split_name: str,
    device: str,
    use_amp: bool = False,
    max_batches: int = 0,
    mean_f1_exclude: Optional[Set[str]] = None,
) -> Dict[str, object]:
    num_classes = {k: len(v) for k, v in VOCAB.items()}
    exclude = set(mean_f1_exclude or ())
    if len(loader.dataset) == 0:
        empty_per_factor = {
            k: {
                "f1": 0.0, "sf1": 0.0, "pf1": 0.0, "posef1": 0.0, "ff1": 0.0, "accuracy": 0.0,
                "per_class_f1": {cls: 0.0 for cls in VOCAB[k]},
                "confusion": [[0 for _ in VOCAB[k]] for _ in VOCAB[k]],
            }
            for k in PROGRAM_KEYS
        }
        return {
            "split": split_name,
            "n_samples": 0,
            "mean_f1": 0.0,
            "mean_f1_all": 0.0,
            "mean_sf1": 0.0,
            "mean_pf1": 0.0,
            "mean_posef1": 0.0,
            "mean_ff1": 0.0,
            "legacy_mean_ff1": 0.0,
            "scalar_mae": 0.0,
            "intent_state_mae": 0.0,
            "per_scalar_mae": {label: 0.0 for label in SCALAR_LABELS},
            "per_intent_state_mae": {label: 0.0 for label in INTENT_STATE_LABELS},
            "pose_mae": 0.0,
            "finger_mae": 0.0,
            "mean_f1_exclude": sorted(exclude),
            "per_factor": empty_per_factor,
        }

    model.eval()

    cls_preds: Dict[str, List[np.ndarray]] = {k: [] for k in PROGRAM_KEYS}
    state_preds: Dict[str, List[np.ndarray]] = {k: [] for k in PROGRAM_KEYS}
    primitive_preds: Dict[str, List[np.ndarray]] = {k: [] for k in PROGRAM_KEYS}
    pose_preds: Dict[str, List[np.ndarray]] = {k: [] for k in PROGRAM_KEYS}
    finger_preds: Dict[str, List[np.ndarray]] = {k: [] for k in PROGRAM_KEYS}
    refs: Dict[str, List[np.ndarray]] = {k: [] for k in PROGRAM_KEYS}
    legacy_finger_preds: Dict[str, List[np.ndarray]] = {k: [] for k in LEGACY_PROGRAM_KEYS}
    legacy_refs: Dict[str, List[np.ndarray]] = {k: [] for k in LEGACY_PROGRAM_KEYS}
    state_abs_sum = np.zeros(NUM_INTENT_STATE_TARGETS, dtype=np.float64)
    state_count = 0
    pose_abs_sum = 0.0
    pose_el_count = 0
    finger_abs_sum = 0.0
    finger_el_count = 0
    n = 0
    window_sec = float(getattr(model, "window_sec", 1.0))
    label_thresholds = resolve_label_thresholds(loader.dataset.cfg if hasattr(loader, "dataset") else {})

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp else torch.amp.autocast("cuda", enabled=False)
    )

    for i, batch in enumerate(loader):
        if max_batches > 0 and i >= max_batches:
            break
        input_key = "emg_clip" if "emg_clip" in batch else "emg"
        emg = batch[input_key].to(device, non_blocking=True)

        with amp_ctx:
            out = model(emg)
        mask = batch.get("window_mask")
        mask_np = mask.reshape(-1).cpu().numpy().astype(bool) if torch.is_tensor(mask) else None

        state_pred_t = out["intent_state"].float().cpu()
        state_tgt_t = batch["intent_state_targets"].float().cpu()
        if state_pred_t.dim() == 3:
            state_pred_t = state_pred_t.reshape(-1, state_pred_t.shape[-1])
            state_tgt_t = state_tgt_t.reshape(-1, state_tgt_t.shape[-1])
            if mask_np is not None:
                state_pred_t = state_pred_t[mask_np]
                state_tgt_t = state_tgt_t[mask_np]
        state_pred = state_pred_t.numpy()
        state_tgt = state_tgt_t.numpy()

        primitive_pred = None
        hier_pred = None
        if "intent_state_v3" in out:
            hier_t = out["intent_state_v3"].float().cpu()
            if hier_t.dim() == 3:
                hier_t = hier_t.reshape(-1, hier_t.shape[-1])
                if mask_np is not None:
                    hier_t = hier_t[mask_np]
            hier_pred = hier_t.numpy()
        if "primitive_state" in out:
            primitive_t = out["primitive_state"].float().cpu()
            if primitive_t.dim() == 3:
                primitive_t = primitive_t.reshape(-1, primitive_t.shape[-1])
                if mask_np is not None:
                    primitive_t = primitive_t[mask_np]
            primitive_pred = primitive_t.numpy()

        pose_pred_t = out["pose"].float().cpu()
        pose_tgt_t = batch["pose_target_normed"].float().cpu()
        if pose_pred_t.dim() == 4:
            pose_pred_t = pose_pred_t.reshape(-1, pose_pred_t.shape[-2], pose_pred_t.shape[-1])
            pose_tgt_t = pose_tgt_t.reshape(-1, pose_tgt_t.shape[-2], pose_tgt_t.shape[-1])
            if mask_np is not None:
                pose_pred_t = pose_pred_t[mask_np]
                pose_tgt_t = pose_tgt_t[mask_np]
        pose_pred_np = pose_pred_t.numpy().transpose(0, 2, 1)
        pose_tgt_np = pose_tgt_t.numpy().transpose(0, 2, 1)

        finger_pred_t = out["finger"].float().cpu()
        finger_tgt_t = batch["finger_target_normed"].float().cpu()
        if finger_pred_t.dim() == 4:
            finger_pred_t = finger_pred_t.reshape(-1, finger_pred_t.shape[-2], finger_pred_t.shape[-1])
            finger_tgt_t = finger_tgt_t.reshape(-1, finger_tgt_t.shape[-2], finger_tgt_t.shape[-1])
            if mask_np is not None:
                finger_pred_t = finger_pred_t[mask_np]
                finger_tgt_t = finger_tgt_t[mask_np]
        finger_pred_np = finger_pred_t.numpy().transpose(0, 2, 1)
        finger_tgt_np = finger_tgt_t.numpy().transpose(0, 2, 1)

        state_abs_sum += np.abs(state_pred - state_tgt).sum(axis=0)
        state_count += state_pred.shape[0]
        pose_abs_sum += float(np.abs(pose_pred_np - pose_tgt_np).sum())
        pose_el_count += int(pose_pred_np.size)
        finger_abs_sum += float(np.abs(finger_pred_np - finger_tgt_np).sum())
        finger_el_count += int(finger_pred_np.size)

        decoded_s = (
            decode_hierarchical_factors(hier_pred, thresholds=label_thresholds)
            if hier_pred is not None else labeler_from_intent_state_batch(state_pred, thresholds=label_thresholds)
        )
        decoded_primitive = (
            decode_factors_from_primitives(primitive_pred, thresholds=label_thresholds)
            if primitive_pred is not None else decoded_s
        )
        decoded_p = hier_labeler_from_pose_batch(pose_pred_np, thresholds=label_thresholds)
        decoded_f = hier_labeler_from_finger_trajectory_batch(
            finger_pred_np, thresholds=label_thresholds
        )
        decoded_legacy_f = legacy_labeler_from_finger_trajectory_batch(
            finger_pred_np, window_sec=window_sec, thresholds=label_thresholds
        )
        for key in PROGRAM_KEYS:
            pred_t = out["logits"][key].argmax(dim=-1).cpu()
            ref_t = batch[FACTOR_LABEL_KEYS[key]].cpu()
            if pred_t.dim() == 2:
                pred_t = pred_t.reshape(-1)
                ref_t = ref_t.reshape(-1)
                if mask_np is not None:
                    pred_t = pred_t[mask_np]
                    ref_t = ref_t[mask_np]
            cls_preds[key].append(pred_t.numpy())
            state_preds[key].append(decoded_s[key])
            primitive_preds[key].append(decoded_primitive[key])
            pose_preds[key].append(decoded_p[key])
            finger_preds[key].append(decoded_f[key])
            refs[key].append(ref_t.numpy())
        for key in LEGACY_PROGRAM_KEYS:
            legacy_finger_preds[key].append(decoded_legacy_f[key])
            legacy_ref_t = batch[f"legacy_{key.lower()}_label"].cpu()
            if legacy_ref_t.dim() == 2:
                legacy_ref_t = legacy_ref_t.reshape(-1)
                if mask_np is not None:
                    legacy_ref_t = legacy_ref_t[mask_np]
            legacy_refs[key].append(legacy_ref_t.numpy())
        n += state_pred.shape[0]

    per_factor: Dict[str, dict] = {}
    for key in PROGRAM_KEYS:
        c_arr = np.concatenate(cls_preds[key]) if cls_preds[key] else np.zeros((0,), dtype=np.int64)
        s_arr = np.concatenate(state_preds[key]) if state_preds[key] else np.zeros((0,), dtype=np.int64)
        prim_arr = np.concatenate(primitive_preds[key]) if primitive_preds[key] else s_arr
        p_arr = np.concatenate(pose_preds[key]) if pose_preds[key] else np.zeros((0,), dtype=np.int64)
        f_arr = np.concatenate(finger_preds[key]) if finger_preds[key] else np.zeros((0,), dtype=np.int64)
        r_arr = np.concatenate(refs[key]) if refs[key] else np.zeros((0,), dtype=np.int64)
        per_factor[key] = {
            "f1": _macro_f1(c_arr, r_arr, num_classes[key]),
            "sf1": _macro_f1(s_arr, r_arr, num_classes[key]),
            "pf1": _macro_f1(prim_arr, r_arr, num_classes[key]),
            "posef1": _macro_f1(p_arr, r_arr, num_classes[key]),
            "ff1": _macro_f1(f_arr, r_arr, num_classes[key]),
            "accuracy": _accuracy(c_arr, r_arr),
            "per_class_f1": {
                IDX2FACTOR[key][c]: v for c, v in _per_class_f1(c_arr, r_arr, num_classes[key]).items()
            },
            "confusion": _confusion(c_arr, r_arr, num_classes[key]),
        }

    all_f1s = [pf["f1"] for pf in per_factor.values()]
    mean_f1_all = float(sum(all_f1s) / max(len(all_f1s), 1))

    def _mean_excluded(field: str) -> float:
        vals = [v[field] for k, v in per_factor.items() if k not in exclude]
        if not vals:
            vals = [v[field] for v in per_factor.values()]
        return float(sum(vals) / max(len(vals), 1))

    mean_f1 = _mean_excluded("f1")
    mean_sf1 = _mean_excluded("sf1")
    mean_pf1 = _mean_excluded("pf1")
    mean_posef1 = _mean_excluded("posef1")
    mean_ff1 = _mean_excluded("ff1")

    legacy_per_factor_ff1: Dict[str, float] = {}
    for key in LEGACY_PROGRAM_KEYS:
        pred = np.concatenate(legacy_finger_preds[key]) if legacy_finger_preds[key] else np.zeros((0,), dtype=np.int64)
        ref = np.concatenate(legacy_refs[key]) if legacy_refs[key] else np.zeros((0,), dtype=np.int64)
        legacy_per_factor_ff1[key] = _macro_f1(pred, ref, num_classes[key])
    legacy_mean_ff1 = float(sum(legacy_per_factor_ff1.values()) / max(len(legacy_per_factor_ff1), 1))

    per_state_mae_arr = (state_abs_sum / max(state_count, 1))
    per_intent_state_mae = {
        INTENT_STATE_LABELS[i]: float(per_state_mae_arr[i]) for i in range(NUM_INTENT_STATE_TARGETS)
    }
    state_mae_overall = float(per_state_mae_arr.mean())
    state_mae_aggregates = float(np.mean([
        per_state_mae_arr[INTENT_INDEX_MEAN_FLEX],
        per_state_mae_arr[INTENT_INDEX_MOTION_DELTA],
        per_state_mae_arr[INTENT_INDEX_ACTIVITY_MAG],
    ]))
    pose_mae = pose_abs_sum / max(pose_el_count, 1)
    finger_mae = finger_abs_sum / max(finger_el_count, 1)

    return {
        "split": split_name,
        "n_samples": n,
        "mean_f1": mean_f1,
        "mean_f1_all": mean_f1_all,
        "mean_sf1": mean_sf1,
        "mean_pf1": mean_pf1,
        "mean_posef1": mean_posef1,
        "mean_ff1": mean_ff1,
        "scalar_mae": state_mae_overall,
        "scalar_mae_aggregates": state_mae_aggregates,
        "intent_state_mae": state_mae_overall,
        "intent_state_mae_aggregates": state_mae_aggregates,
        "per_scalar_mae": per_intent_state_mae,
        "per_intent_state_mae": per_intent_state_mae,
        "legacy_mean_ff1": legacy_mean_ff1,
        "legacy_per_factor_ff1": legacy_per_factor_ff1,
        "pose_mae": pose_mae,
        "finger_mae": finger_mae,
        "mean_f1_exclude": sorted(exclude),
        "per_factor": per_factor,
    }


def _format_split_row(name: str, m: Mapping[str, object]) -> str:
    pf = m["per_factor"]  # type: ignore[index]
    return (
        f"  {name:<26s} {float(m['mean_f1']):.3f}  "
        + " ".join(f"{pf[k]['f1']:.3f}" for k in PROGRAM_KEYS)
        + f"   {float(m['mean_posef1']):.3f}  {float(m['mean_ff1']):.3f}  "
        f"{float(m['mean_sf1']):.3f}  {float(m['pose_mae']):.3f}  "
        f"{float(m['finger_mae']):.3f}  {float(m['scalar_mae']):.3f}"
    )


def _print_split(name: str, m: Mapping[str, object], full_report: bool = False):
    print(f"\n  Split: {name}")
    print(f"    n_samples              : {m['n_samples']}")
    print(f"    mean F1     (classifier): {float(m['mean_f1']):.3f}")
    print(f"    mean pF1    (primitive) : {float(m.get('mean_pf1', m.get('mean_sf1', 0.0))):.3f}")
    print(f"    mean poseF1 (labeler←pose)   : {float(m['mean_posef1']):.3f}")
    print(f"    mean fF1    (labeler←fingers): {float(m['mean_ff1']):.3f}")
    print(f"    mean sF1    (labeler←state)  : {float(m['mean_sf1']):.3f}")
    print(f"    legacy fF1  (v7 speed diag) : {float(m.get('legacy_mean_ff1', 0.0)):.3f}")
    print(f"    pose MAE (normalized)   : {float(m['pose_mae']):.3f}")
    print(f"    finger MAE (normalized) : {float(m['finger_mae']):.3f}")
    print(f"    intent-state MAE        : {float(m.get('intent_state_mae', m['scalar_mae'])):.3f}")
    print(f"    intent-state agg MAE    : {float(m.get('intent_state_mae_aggregates', m.get('scalar_mae_aggregates', 0.0))):.3f}")
    for key in PROGRAM_KEYS:
        pf = m["per_factor"][key]  # type: ignore[index]
        print(
            f"    {key:<9s} F1={pf['f1']:.3f} pF1={pf.get('pf1', pf.get('sf1', 0.0)):.3f} poseF1={pf['posef1']:.3f} "
            f"fF1={pf['ff1']:.3f} sF1={pf['sf1']:.3f} acc={pf['accuracy']:.3f}"
        )
        if full_report:
            classes = IDX2FACTOR[key]
            per_class = pf["per_class_f1"]
            for c_idx, c_name in classes.items():
                val = per_class.get(c_name, float("nan"))
                print(f"        {c_name:<14s} F1={val:.3f}")
    if full_report:
        print(f"    per-intent-state MAE:")
        for label in INTENT_STATE_LABELS:
            val = float(m["per_intent_state_mae"][label])  # type: ignore[index]
            print(f"        {label:<16s} {val:.4f}")


# -------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Evaluate a v7 EMG intent checkpoint")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--out", default=None, metavar="DIR", help="Output directory for results")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--max-batches", type=int, default=0, help="Cap batches per split (0 = unlimited)")
    parser.add_argument("--no-ema", action="store_true", help="Do not swap in EMA weights")
    parser.add_argument("--full-report", action="store_true",
                        help="Print per-class F1 and per-scalar MAE for every factor")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = data_cfg_with_labeler(cfg)
    train_cfg = cfg["training"]
    eval_cfg = cfg["eval"]

    print(f"\n{'=' * 62}")
    print("  EMG Intent — v7 evaluation")
    print(f"  Config     : {args.config}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"{'=' * 62}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"  Device     : {device}")
    print(f"  AMP        : {use_amp}")

    model_type = str(cfg.get("model", {}).get("type", "")).lower()
    sequence_training = bool(data_cfg.get("sequence_training", False)) or float(data_cfg.get("clip_sec", data_cfg.get("window_sec", 1.0))) > float(data_cfg.get("window_sec", 1.0)) + 1e-6
    if model_type in {"hierarchical", "hier_intent", "hier_intent_v1", "calibrated_context", "calibrated_context_v1"}:
        model = HierarchicalIntentModel(cfg).to(device)
    elif model_type == "primitive":
        model = PrimitiveEMGIntentModel(cfg).to(device)
    elif model_type == "sequence" or sequence_training:
        model = SequenceEMGIntentModel(cfg).to(device)
    else:
        model = EMGIntentModel(cfg).to(device)
    load_checkpoint(model, args.checkpoint, device, use_ema=not args.no_ema)

    batch_size = args.batch_size or int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 0))
    out_dir = args.out or train_cfg.get("save_dir", "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    mean_f1_exclude: Set[str] = {str(k) for k in (train_cfg.get("mean_f1_exclude_factors") or [])}
    if mean_f1_exclude:
        print(f"  mean_F1 excludes : {sorted(mean_f1_exclude)}")

    all_results: Dict[str, dict] = {}
    for split_name in eval_cfg["splits"]:
        print(f"\n  Loading split: {split_name}")
        loader, _ = get_dataloader(
            data_cfg, split=split_name, batch_size=batch_size, num_workers=num_workers,
        )
        result = eval_split(
            model, loader, split_name, device,
            use_amp=use_amp, max_batches=args.max_batches,
            mean_f1_exclude=mean_f1_exclude,
        )
        _print_split(split_name, result, full_report=args.full_report)
        all_results[split_name] = result
        with open(os.path.join(out_dir, f"eval_{split_name}.json"), "w") as f:
            json.dump(result, f, indent=2)

    def _avg(field: str) -> float:
        vals = [r[field] for r in all_results.values() if r["n_samples"] > 0]
        return float(sum(vals) / max(len(vals), 1))

    avg_f1 = _avg("mean_f1")
    avg_f1_all = _avg("mean_f1_all")
    avg_sf1 = _avg("mean_sf1")
    avg_pf1 = _avg("mean_pf1")
    avg_posef1 = _avg("mean_posef1")
    avg_ff1 = _avg("mean_ff1")
    avg_mae = _avg("scalar_mae")
    avg_agg_mae = _avg("scalar_mae_aggregates")
    avg_pose_mae = _avg("pose_mae")
    avg_finger_mae = _avg("finger_mae")

    print(f"\n{'=' * 62}")
    header = (
        f"  {'Split':<26s} {'F1':>6s}  "
        + " ".join(f"{k[:4]:>5s}" for k in PROGRAM_KEYS)
        + f"   {'pF1':>5s}  {'fF1':>5s}  {'sF1':>5s}  {'pMAE':>5s}  {'fMAE':>5s}  {'sMAE':>5s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, m in all_results.items():
        print(_format_split_row(name, m))
    print(
        f"  {'Average':<26s} {avg_f1:.3f}"
        f"{'':28s}{avg_posef1:.3f}  {avg_ff1:.3f}  {avg_sf1:.3f}  "
        f"{avg_pose_mae:.3f}  {avg_finger_mae:.3f}  {avg_mae:.3f}"
    )
    print(f"{'=' * 62}\n")

    summary = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "avg_mean_f1": avg_f1,
        "avg_mean_f1_all_factors": avg_f1_all,
        "avg_mean_sf1": avg_sf1,
        "avg_mean_pf1": avg_pf1,
        "avg_mean_posef1": avg_posef1,
        "avg_mean_ff1": avg_ff1,
        "avg_scalar_mae": avg_mae,
        "avg_scalar_mae_aggregates": avg_agg_mae,
        "avg_pose_mae": avg_pose_mae,
        "avg_finger_mae": avg_finger_mae,
        "mean_f1_exclude": sorted(mean_f1_exclude),
        "splits": all_results,
    }
    summary_path = os.path.join(out_dir, "eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary written: {summary_path}\n")


if __name__ == "__main__":
    main()
