"""Evaluate program-intent v5 checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.program_intent import (
    HAND_CONTEXTS,
    MOTION_STYLES,
    MOVING_HANDS,
    OBJECT_CONTEXTS,
    PROGRAM_ACTION_TOKEN_COUNT,
    PROGRAM_FAMILIES,
    PROGRAM_TAGS,
    STAGE_NAMES,
    audit_program_metadata,
)
from data.vocab import PROGRAM_KEYS, VOCAB
from models.program_intent_model import ProgramIntentModel
from train.program_trainer import (
    _aggregate_sessions,
    _binary_macro_f1,
    _fewshot_feature_views,
    _fewshot_stage_summary,
    _macro_f1,
    _semantic_feature_matrix,
)

_DIAG_BATCH_KEYS = {
    "HANDSHAPE": "program_aux_handshape_label",
    "FINGERS": "program_aux_fingers_label",
    "MOTION": "program_aux_motion_label",
    "ACTIVITY": "program_aux_activity_label",
}


def _accuracy(pred: np.ndarray, ref: np.ndarray) -> float:
    return float((pred == ref).mean()) if ref.size else 0.0


def _collect(model, loader, device: str, max_batches: int) -> Dict[str, Any]:
    model.eval()
    pack: Dict[str, list] = defaultdict(list)
    use_amp = device.startswith("cuda")
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
                break
            emg = batch["emg_clip"].to(device, non_blocking=True)
            pose_features = batch.get("program_pose_features")
            if torch.is_tensor(pose_features):
                pose_features = pose_features.to(device, non_blocking=True)
            pose_action_features = batch.get("program_action_features")
            if torch.is_tensor(pose_action_features):
                pose_action_features = pose_action_features.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(emg, pose_features=pose_features, pose_action_features=pose_action_features)
            else:
                out = model(emg, pose_features=pose_features, pose_action_features=pose_action_features)
            for key in (
                "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
                "object_context_logits", "moving_hand_logits", "stage_logits"
            ):
                if key in out:
                    pack[key].append(out[key].float().cpu().numpy())
            if "stage_semantic_prototypes" in out and not pack.get("stage_semantic_prototypes"):
                pack["stage_semantic_prototypes"].append(out["stage_semantic_prototypes"].float().cpu().numpy())
            if "action_hist" in out:
                pack["action_token_hist"].append(out["action_hist"].float().cpu().numpy())
            elif "action_hist_logits" in out:
                pack["action_token_hist"].append(torch.softmax(out["action_hist_logits"].float(), dim=-1).cpu().numpy())
            if "action_token_logits" in out:
                alog = out["action_token_logits"].float()
                aprob = torch.softmax(alog, dim=-1)
                pack["action_token_seq_hist"].append(
                    aprob.reshape(aprob.shape[0], -1, aprob.shape[-1]).mean(dim=1).cpu().numpy()
                )
                pack["action_token_pred"].append(alog.argmax(dim=-1).reshape(-1).cpu().numpy())
            if "program_action_token_label" in batch:
                pack["action_token_ref"].append(batch["program_action_token_label"].reshape(-1).cpu().numpy())
            if "program_action_token_soft" in batch:
                soft = batch["program_action_token_soft"].float()
                pack["action_token_soft_ref_hist"].append(
                    soft.reshape(soft.shape[0], -1, soft.shape[-1]).mean(dim=1).cpu().numpy()
                )
            diag_logits = out.get("clip_diagnostic_logits") if isinstance(out.get("clip_diagnostic_logits"), Mapping) else out.get("diagnostic_logits")
            if isinstance(diag_logits, Mapping):
                for factor, logits in diag_logits.items():
                    pack[f"diag_logits_{factor}"].append(logits.float().reshape(-1, logits.shape[-1]).cpu().numpy())
            for factor, batch_key in _DIAG_BATCH_KEYS.items():
                if batch_key in batch:
                    pack[f"diag_ref_{factor}"].append(batch[batch_key].reshape(-1).cpu().numpy())
            pack["stage_emb"].append(out["embeddings"]["stage"].float().cpu().numpy())
            clip_emb = out.get("clip_embeddings")
            if isinstance(clip_emb, Mapping) and "stage" in clip_emb:
                cemb = clip_emb["stage"].float()
                pack["clip_stage_emb_mean"].append(cemb.mean(dim=1).cpu().numpy())
                pack["clip_stage_emb_std"].append(cemb.std(dim=1, unbiased=False).cpu().numpy())
                bag_w = out.get("bag_weights")
                if torch.is_tensor(bag_w) and bag_w.shape[:2] == cemb.shape[:2]:
                    weighted = torch.sum(cemb * bag_w.float().unsqueeze(-1), dim=1)
                    pack["clip_stage_emb_attn"].append(weighted.cpu().numpy())
            teacher = out.get("teacher")
            if isinstance(teacher, Mapping):
                for key in (
                    "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
                    "object_context_logits", "moving_hand_logits", "stage_logits"
                ):
                    if key in teacher:
                        pack[f"teacher_{key}"].append(teacher[key].float().cpu().numpy())
                if "stage_semantic_prototypes" in teacher and not pack.get("teacher_stage_semantic_prototypes"):
                    pack["teacher_stage_semantic_prototypes"].append(
                        teacher["stage_semantic_prototypes"].float().cpu().numpy()
                    )
                pack["teacher_stage_emb"].append(teacher["embeddings"]["stage"].float().cpu().numpy())
                teacher_clip_emb = teacher.get("clip_embeddings")
                if isinstance(teacher_clip_emb, Mapping) and "stage" in teacher_clip_emb:
                    tcemb = teacher_clip_emb["stage"].float()
                    pack["teacher_clip_stage_emb_mean"].append(tcemb.mean(dim=1).cpu().numpy())
                    pack["teacher_clip_stage_emb_std"].append(tcemb.std(dim=1, unbiased=False).cpu().numpy())
                    tbag_w = teacher.get("bag_weights")
                    if torch.is_tensor(tbag_w) and tbag_w.shape[:2] == tcemb.shape[:2]:
                        weighted = torch.sum(tcemb * tbag_w.float().unsqueeze(-1), dim=1)
                        pack["teacher_clip_stage_emb_attn"].append(weighted.cpu().numpy())
                if "action_hist" in teacher:
                    pack["teacher_action_token_hist"].append(teacher["action_hist"].float().cpu().numpy())
                elif "action_hist_logits" in teacher:
                    pack["teacher_action_token_hist"].append(
                        torch.softmax(teacher["action_hist_logits"].float(), dim=-1).cpu().numpy()
                    )
                if "action_token_logits" in teacher:
                    tlog = teacher["action_token_logits"].float()
                    tprob = torch.softmax(tlog, dim=-1)
                    pack["teacher_action_token_seq_hist"].append(
                        tprob.reshape(tprob.shape[0], -1, tprob.shape[-1]).mean(dim=1).cpu().numpy()
                    )
                    pack["teacher_action_token_pred"].append(tlog.argmax(dim=-1).reshape(-1).cpu().numpy())
            pack["family"].append(batch["program_family_label"].cpu().numpy())
            pack["tags"].append(batch["program_tag_multi"].float().cpu().numpy())
            if "hand_context_label" in batch:
                pack["hand_context"].append(batch["hand_context_label"].cpu().numpy())
            if "motion_style_label" in batch:
                pack["motion_style"].append(batch["motion_style_label"].cpu().numpy())
            if "object_context_label" in batch:
                pack["object_context"].append(batch["object_context_label"].cpu().numpy())
            pack["moving_hand"].append(batch["moving_hand_label"].cpu().numpy())
            pack["stage"].append(batch["program_stage_label"].cpu().numpy())
            pack["stage_seen"].append(batch["program_stage_seen"].cpu().numpy().astype(bool))
            pack["session_id"].extend(batch["session_id"])
    out = {}
    for key, vals in pack.items():
        if key == "session_id":
            out[key] = vals
        elif key in {"stage_semantic_prototypes", "teacher_stage_semantic_prototypes"}:
            out[key] = vals[0] if vals else np.zeros((0,), dtype=np.float32)
        else:
            out[key] = np.concatenate(vals, axis=0) if vals else np.zeros((0,), dtype=np.float32)
    return out


def _teacher_pack(pack: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if "teacher_stage_logits" not in pack or "teacher_stage_emb" not in pack:
        return None
    out: Dict[str, Any] = {
        "session_id": pack.get("session_id", []),
        "family": pack.get("family", np.zeros((0,), dtype=np.int64)),
        "tags": pack.get("tags", np.zeros((0, len(PROGRAM_TAGS)), dtype=np.float32)),
        "hand_context": pack.get("hand_context", np.zeros((0,), dtype=np.int64)),
        "motion_style": pack.get("motion_style", np.zeros((0,), dtype=np.int64)),
        "object_context": pack.get("object_context", np.zeros((0,), dtype=np.int64)),
        "moving_hand": pack.get("moving_hand", np.zeros((0,), dtype=np.int64)),
        "stage": pack.get("stage", np.zeros((0,), dtype=np.int64)),
        "stage_seen": pack.get("stage_seen", np.zeros((0,), dtype=bool)),
        "stage_emb": pack["teacher_stage_emb"],
        "action_token_hist": pack.get("teacher_action_token_hist", np.zeros((0, PROGRAM_ACTION_TOKEN_COUNT), dtype=np.float32)),
        "action_token_soft_ref_hist": pack.get("action_token_soft_ref_hist", np.zeros((0, PROGRAM_ACTION_TOKEN_COUNT), dtype=np.float32)),
        "clip_stage_emb_mean": pack.get("teacher_clip_stage_emb_mean", np.zeros((0,), dtype=np.float32)),
        "clip_stage_emb_std": pack.get("teacher_clip_stage_emb_std", np.zeros((0,), dtype=np.float32)),
        "clip_stage_emb_attn": pack.get("teacher_clip_stage_emb_attn", np.zeros((0,), dtype=np.float32)),
        "action_token_pred": pack.get("teacher_action_token_pred", np.zeros((0,), dtype=np.int64)),
        "action_token_ref": pack.get("action_token_ref", np.zeros((0,), dtype=np.int64)),
    }
    for key in (
        "family_logits", "tag_logits", "hand_context_logits", "motion_style_logits",
        "object_context_logits", "moving_hand_logits", "stage_logits"
    ):
        tkey = f"teacher_{key}"
        if tkey in pack:
            out[key] = pack[tkey]
    if "teacher_stage_semantic_prototypes" in pack:
        out["stage_semantic_prototypes"] = pack["teacher_stage_semantic_prototypes"]
    return out


def _metrics(pack: Mapping[str, Any], primary_tag_mask: np.ndarray, train_stage_mask: np.ndarray, split: str) -> Dict[str, Any]:
    family = np.asarray(pack["family"], dtype=np.int64)
    tags = np.asarray(pack["tags"], dtype=np.float32)
    moving = np.asarray(pack["moving_hand"], dtype=np.int64)
    stage = np.asarray(pack["stage"], dtype=np.int64)
    fam_pred = np.asarray(pack["family_logits"]).argmax(axis=1).astype(np.int64)
    tag_pred = (1.0 / (1.0 + np.exp(-np.asarray(pack["tag_logits"]))) >= 0.5).astype(np.float32)
    mov_pred = np.asarray(pack["moving_hand_logits"]).argmax(axis=1).astype(np.int64)
    stage_pred = np.asarray(pack["stage_logits"]).argmax(axis=1).astype(np.int64)
    stage_mask = train_stage_mask if split == "held_out_user" else None
    out = {
        "n_samples": int(family.shape[0]),
        "family_macro_f1": _macro_f1(fam_pred, family, len(PROGRAM_FAMILIES)),
        "family_accuracy": _accuracy(fam_pred, family),
        "tag_macro_f1": _binary_macro_f1(tag_pred, tags, primary_tag_mask),
        "primitive_macro_f1": _binary_macro_f1(tag_pred, tags, primary_tag_mask),
        "moving_hand_macro_f1": _macro_f1(mov_pred, moving, len(MOVING_HANDS)),
        "moving_hand_accuracy": _accuracy(mov_pred, moving),
        "stage_macro_f1": _macro_f1(stage_pred, stage, len(STAGE_NAMES), stage_mask),
        "stage_accuracy": _accuracy(stage_pred, stage),
    }
    if "hand_context_logits" in pack and "hand_context" in pack and np.asarray(pack["hand_context_logits"]).ndim == 2:
        pred = np.asarray(pack["hand_context_logits"]).argmax(axis=1).astype(np.int64)
        ref = np.asarray(pack["hand_context"], dtype=np.int64)
        out["hand_context_macro_f1"] = _macro_f1(pred, ref, len(HAND_CONTEXTS))
        out["hand_context_accuracy"] = _accuracy(pred, ref)
    if "motion_style_logits" in pack and "motion_style" in pack and np.asarray(pack["motion_style_logits"]).ndim == 2:
        pred = np.asarray(pack["motion_style_logits"]).argmax(axis=1).astype(np.int64)
        ref = np.asarray(pack["motion_style"], dtype=np.int64)
        out["motion_style_macro_f1"] = _macro_f1(pred, ref, len(MOTION_STYLES))
        out["motion_style_accuracy"] = _accuracy(pred, ref)
    if "object_context_logits" in pack and "object_context" in pack and np.asarray(pack["object_context_logits"]).ndim == 2:
        pred = np.asarray(pack["object_context_logits"]).argmax(axis=1).astype(np.int64)
        ref = np.asarray(pack["object_context"], dtype=np.int64)
        out["object_context_macro_f1"] = _macro_f1(pred, ref, len(OBJECT_CONTEXTS))
        out["object_context_accuracy"] = _accuracy(pred, ref)
    diag_scores = []
    diag_detail: Dict[str, float] = {}
    for factor in PROGRAM_KEYS:
        log_key = f"diag_logits_{factor}"
        ref_key = f"diag_ref_{factor}"
        if log_key not in pack or ref_key not in pack:
            continue
        logits = np.asarray(pack[log_key])
        ref = np.asarray(pack[ref_key], dtype=np.int64)
        if logits.ndim != 2 or ref.size == 0:
            continue
        pred = logits.argmax(axis=1).astype(np.int64)
        f1 = _macro_f1(pred, ref, len(VOCAB[factor]))
        diag_detail[f"{factor.lower()}_f1"] = f1
        diag_scores.append(f1)
    if diag_scores:
        out["pose_factor_macro_f1"] = float(np.mean(diag_scores))
        out["pose_factor_f1"] = diag_detail
    if "action_token_pred" in pack and "action_token_ref" in pack:
        pred = np.asarray(pack["action_token_pred"], dtype=np.int64).reshape(-1)
        ref = np.asarray(pack["action_token_ref"], dtype=np.int64).reshape(-1)
        if pred.size and ref.size and pred.shape[0] == ref.shape[0]:
            out["action_token_macro_f1"] = _macro_f1(pred, ref, PROGRAM_ACTION_TOKEN_COUNT)
            out["action_token_accuracy"] = _accuracy(pred, ref)
    if "action_token_hist" in pack and "action_token_soft_ref_hist" in pack:
        pred_hist = np.asarray(pack["action_token_hist"], dtype=np.float32)
        ref_hist = np.asarray(pack["action_token_soft_ref_hist"], dtype=np.float32)
        if pred_hist.shape == ref_hist.shape and pred_hist.ndim == 2:
            pred_hist = pred_hist / np.maximum(pred_hist.sum(axis=1, keepdims=True), 1e-8)
            ref_hist = ref_hist / np.maximum(ref_hist.sum(axis=1, keepdims=True), 1e-8)
            kl = ref_hist * (np.log(np.maximum(ref_hist, 1e-8)) - np.log(np.maximum(pred_hist, 1e-8)))
            out["action_token_hist_kl"] = float(kl.sum(axis=1).mean())
            out["action_token_hist_mse"] = float(((pred_hist - ref_hist) ** 2).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate program_intent_v5")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--support-sizes", nargs="*", type=int, default=None)
    ap.add_argument("--fewshot-seeds", type=int, default=None)
    ap.add_argument("--support-mode", default=None)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["phase"] = "program_intent_v5"
    cfg.setdefault("data", {})["task"] = "program_intent_v5"
    cfg.setdefault("model", {})["type"] = "program_intent_v5"
    audit = audit_program_metadata(cfg["data"]["metadata_path"])
    primary_tag_mask = np.asarray(audit["primary_tag_mask"], dtype=bool)
    train_stage_mask = np.asarray(audit["train_stage_mask"], dtype=bool)
    support_sizes = args.support_sizes or list(cfg.get("eval", {}).get("support_sizes", [0, 1, 2, 4, 8, 16, 32]))
    fewshot_seed_count = max(int(args.fewshot_seeds if args.fewshot_seeds is not None else cfg.get("eval", {}).get("fewshot_seeds", 10)), 1)
    base_seed = int(cfg.get("training", {}).get("seed", 42))
    fewshot_seeds = [base_seed + 1009 * i for i in range(fewshot_seed_count)]
    support_mode = str(args.support_mode or cfg.get("eval", {}).get("support_mode", "sessions_per_class"))
    train_cfg = dict(cfg.get("training", {}) or {})
    adapter_cfg = {
        "temperature": float(train_cfg.get("program_adapter_temperature", train_cfg.get("prototype_temperature", 0.12))),
        "ridge_alpha": float(train_cfg.get("program_adapter_ridge_alpha", 1.0)),
        "raw_weight": float(train_cfg.get("program_adapter_raw_weight", 0.10)),
        "prototype_weight": float(train_cfg.get("program_adapter_prototype_weight", 0.45)),
        "ridge_weight": float(train_cfg.get("program_adapter_ridge_weight", 0.25)),
        "semantic_weight": float(train_cfg.get("program_adapter_semantic_weight", 0.20)),
        "transductive_steps": int(train_cfg.get("program_adapter_transductive_steps", 3)),
        "transductive_query_weight": float(train_cfg.get("program_adapter_transductive_query_weight", 0.25)),
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ProgramIntentModel(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt)
    current = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in current and tuple(v.shape) == tuple(current[k].shape)}
    skipped = sorted(set(state) - set(compatible))
    model.load_state_dict(compatible, strict=False)
    if skipped:
        print(f"[WARN] Skipped {len(skipped)} incompatible/missing checkpoint tensors for program_intent_v5 evaluator.")

    result = {"checkpoint": args.checkpoint, "metadata_audit": audit, "splits": {}}
    for split in cfg.get("eval", {}).get("splits", ["held_out_user", "held_out_stage", "held_out_user_stage"]):
        loader, _ = get_dataloader(
            cfg["data"],
            split=split,
            batch_size=int(cfg.get("training", {}).get("batch_size", 16)),
            num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        )
        clip = _collect(model, loader, device, args.max_batches)
        sess = _aggregate_sessions(clip)
        if "stage_semantic_prototypes" in clip:
            sess["stage_semantic_prototypes"] = clip["stage_semantic_prototypes"]
        hist_weight = float(train_cfg.get("program_action_hist_fewshot_weight", 1.0))
        semantic_weight = float(train_cfg.get("program_semantic_fewshot_weight", 0.75))
        official_view = str(train_cfg.get("program_official_fewshot_view", "embedding_token_hist"))
        semantic_feat = _semantic_feature_matrix(sess)
        views = _fewshot_feature_views(
            np.asarray(sess["stage_emb"]),
            np.asarray(sess["action_token_hist"], dtype=np.float32)
            if "action_token_hist" in sess and np.asarray(sess["action_token_hist"]).ndim == 2
            else None,
            hist_weight,
            semantic_feat=semantic_feat,
            semantic_weight=semantic_weight,
            clip_stage_emb_mean=np.asarray(sess.get("clip_stage_emb_mean"), dtype=np.float32)
            if "clip_stage_emb_mean" in sess else None,
            clip_stage_emb_std=np.asarray(sess.get("clip_stage_emb_std"), dtype=np.float32)
            if "clip_stage_emb_std" in sess else None,
            clip_stage_emb_attn=np.asarray(sess.get("clip_stage_emb_attn"), dtype=np.float32)
            if "clip_stage_emb_attn" in sess else None,
        )
        official_view = official_view if official_view in views else "embedding_token_hist"
        stage_emb, feature_blocks = views[official_view]
        sem_proto_raw = np.asarray(sess.get("stage_semantic_prototypes")) if "stage_semantic_prototypes" in sess else None
        sem_proto = sem_proto_raw
        if sem_proto is not None and getattr(sem_proto, "ndim", 0) == 2 and sem_proto.shape[1] != stage_emb.shape[1]:
            sem_proto = None
        few = {
            str(k): _fewshot_stage_summary(
                stage_emb,
                np.asarray(sess["stage"], dtype=np.int64),
                sess["session_id"],
                int(k),
                fewshot_seeds,
                support_mode=support_mode,
                stage_logits=np.asarray(sess["stage_logits"]),
                semantic_prototypes=sem_proto,
                adapter_cfg=adapter_cfg,
                feature_blocks=feature_blocks,
            )
            for k in support_sizes
        }
        few_modes = {}
        for mode, (mode_emb, mode_blocks) in views.items():
            mode_sem = (
                sem_proto_raw
                if mode == "embedding"
                and sem_proto_raw is not None
                and getattr(sem_proto_raw, "ndim", 0) == 2
                and sem_proto_raw.shape[1] == mode_emb.shape[1]
                else None
            )
            few_modes[mode] = {
                str(k): _fewshot_stage_summary(
                    mode_emb,
                    np.asarray(sess["stage"], dtype=np.int64),
                    sess["session_id"],
                    int(k),
                    fewshot_seeds,
                    support_mode=support_mode,
                    stage_logits=np.asarray(sess["stage_logits"]),
                    semantic_prototypes=mode_sem,
                    adapter_cfg=adapter_cfg,
                    feature_blocks=mode_blocks,
                )
                for k in support_sizes
            }
        split_result = {
            "clip": _metrics(clip, primary_tag_mask, train_stage_mask, split),
            "session": _metrics(sess, primary_tag_mask, train_stage_mask, split),
            "few_shot_stage": few,
            "few_shot_feature_modes": few_modes,
            "official_fewshot_feature_view": official_view,
        }
        teacher_clip = _teacher_pack(clip)
        if teacher_clip is not None:
            teacher_sess = _aggregate_sessions(teacher_clip)
            if "stage_semantic_prototypes" in teacher_clip:
                teacher_sess["stage_semantic_prototypes"] = teacher_clip["stage_semantic_prototypes"]
            teacher_semantic_feat = _semantic_feature_matrix(teacher_sess)
            teacher_views = _fewshot_feature_views(
                np.asarray(teacher_sess["stage_emb"]),
                np.asarray(teacher_sess["action_token_hist"], dtype=np.float32)
                if "action_token_hist" in teacher_sess and np.asarray(teacher_sess["action_token_hist"]).ndim == 2
                else None,
                hist_weight,
                semantic_feat=teacher_semantic_feat,
                semantic_weight=semantic_weight,
                clip_stage_emb_mean=np.asarray(teacher_sess.get("clip_stage_emb_mean"), dtype=np.float32)
                if "clip_stage_emb_mean" in teacher_sess else None,
                clip_stage_emb_std=np.asarray(teacher_sess.get("clip_stage_emb_std"), dtype=np.float32)
                if "clip_stage_emb_std" in teacher_sess else None,
                clip_stage_emb_attn=np.asarray(teacher_sess.get("clip_stage_emb_attn"), dtype=np.float32)
                if "clip_stage_emb_attn" in teacher_sess else None,
            )
            teacher_official_view = official_view if official_view in teacher_views else "embedding_token_hist"
            teacher_stage_emb, teacher_blocks = teacher_views[teacher_official_view]
            teacher_sem_proto_raw = (
                np.asarray(teacher_sess.get("stage_semantic_prototypes"))
                if "stage_semantic_prototypes" in teacher_sess else None
            )
            teacher_sem_proto = teacher_sem_proto_raw
            if (
                teacher_sem_proto is not None
                and getattr(teacher_sem_proto, "ndim", 0) == 2
                and teacher_sem_proto.shape[1] != teacher_stage_emb.shape[1]
            ):
                teacher_sem_proto = None
            teacher_few = {
                str(k): _fewshot_stage_summary(
                    teacher_stage_emb,
                    np.asarray(teacher_sess["stage"], dtype=np.int64),
                    teacher_sess["session_id"],
                    int(k),
                    fewshot_seeds,
                    support_mode=support_mode,
                    stage_logits=np.asarray(teacher_sess["stage_logits"]),
                    semantic_prototypes=teacher_sem_proto,
                    adapter_cfg=adapter_cfg,
                    feature_blocks=teacher_blocks,
                )
                for k in support_sizes
            }
            teacher_few_modes = {}
            for mode, (mode_emb, mode_blocks) in teacher_views.items():
                mode_sem = (
                    teacher_sem_proto_raw
                    if mode == "embedding"
                    and teacher_sem_proto_raw is not None
                    and getattr(teacher_sem_proto_raw, "ndim", 0) == 2
                    and teacher_sem_proto_raw.shape[1] == mode_emb.shape[1]
                    else None
                )
                teacher_few_modes[mode] = {
                    str(k): _fewshot_stage_summary(
                        mode_emb,
                        np.asarray(teacher_sess["stage"], dtype=np.int64),
                        teacher_sess["session_id"],
                        int(k),
                        fewshot_seeds,
                        support_mode=support_mode,
                        stage_logits=np.asarray(teacher_sess["stage_logits"]),
                        semantic_prototypes=mode_sem,
                        adapter_cfg=adapter_cfg,
                        feature_blocks=mode_blocks,
                    )
                    for k in support_sizes
                }
            split_result["teacher"] = {
                "clip": _metrics(teacher_clip, primary_tag_mask, train_stage_mask, split),
                "session": _metrics(teacher_sess, primary_tag_mask, train_stage_mask, split),
                "few_shot_stage": teacher_few,
                "few_shot_feature_modes": teacher_few_modes,
                "official_fewshot_feature_view": teacher_official_view,
            }
        result["splits"][split] = split_result
    vals = [v["session"]["stage_macro_f1"] for v in result["splits"].values() if v["session"]["n_samples"] > 0]
    result["avg_session_stage_f1"] = float(np.mean(vals)) if vals else 0.0
    out_path = args.out or os.path.join(cfg.get("training", {}).get("save_dir", "checkpoints/intent_v7"), "program_eval.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v["session"] for k, v in result["splits"].items()}, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
