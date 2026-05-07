"""Preflight gates for program-intent v2/v3."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.program_intent import (
    PROGRAM_FAMILIES,
    PROGRAM_ACTION_TOKEN_COUNT,
    PROGRAM_TAGS,
    STAGE_NAMES,
    audit_program_metadata,
)
from models.program_intent_model import ProgramIntentModel
from train.program_trainer import ProgramTrainer, _binary_macro_f1, _macro_f1


def _batch_metrics(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    fam = batch["program_family_label"].detach().cpu().numpy()
    tags = batch["program_tag_multi"].detach().cpu().numpy()
    stage = batch["program_stage_label"].detach().cpu().numpy()
    tag_mask = batch["primary_tag_mask"].detach().cpu().numpy().astype(bool)
    fam_pred = out["family_logits"].argmax(dim=-1).detach().cpu().numpy()
    tag_pred = (torch.sigmoid(out["tag_logits"]) >= 0.5).detach().cpu().numpy().astype(np.float32)
    stage_pred = out["stage_logits"].argmax(dim=-1).detach().cpu().numpy()
    metrics = {
        "family_f1": _macro_f1(fam_pred, fam, len(PROGRAM_FAMILIES)),
        "tag_f1": _binary_macro_f1(tag_pred, tags, tag_mask),
        "stage_f1": _macro_f1(stage_pred, stage, len(STAGE_NAMES)),
    }
    if "program_action_token_label" in batch and "action_token_logits" in out:
        ap = out["action_token_logits"].argmax(dim=-1).detach().cpu().numpy().reshape(-1)
        ar = batch["program_action_token_label"].detach().cpu().numpy().reshape(-1)
        metrics["action_token_f1"] = _macro_f1(ap, ar, PROGRAM_ACTION_TOKEN_COUNT)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="program_intent_v5 preflight gates")
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--min-overfit-f1", type=float, default=0.95)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/intent_v7/program_preflight.json")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["phase"] = "program_intent_v5"
    cfg.setdefault("data", {})["task"] = "program_intent_v5"
    cfg.setdefault("model", {})["type"] = "program_intent_v5"
    cfg.setdefault("training", {})["batch_size"] = args.batch_size
    cfg["training"]["num_workers"] = args.num_workers
    audit = audit_program_metadata(cfg["data"]["metadata_path"])
    if audit["num_stages"] != len(STAGE_NAMES):
        raise SystemExit(f"[FAIL] metadata has {audit['num_stages']} mapped stages, expected {len(STAGE_NAMES)}")
    if audit["missing_train_families"]:
        raise SystemExit(f"[FAIL] family has no train support: {audit['missing_train_families']}")
    if audit["train_seen_stage_count"] >= audit["num_stages"]:
        raise SystemExit("[FAIL] expected at least one held-out-stage class for zero-shot/few-shot protocol")

    loader, sampler = get_dataloader(cfg["data"], "train", args.batch_size, num_workers=args.num_workers)
    batch = next(iter(loader))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ProgramIntentModel(cfg).to(device)
    trainer = ProgramTrainer(model, loader, {}, cfg, device=device, train_sampler=sampler)
    trainer._fit_weights()
    moved = trainer._move(batch)
    tensors = []
    with torch.no_grad():
        out = model(
            moved["emg_clip"],
            pose_features=moved.get("program_pose_features"),
            pose_action_features=moved.get("program_action_features"),
        )
        tensors.extend([
            out["family_logits"], out["tag_logits"], out["hand_context_logits"],
            out["motion_style_logits"], out["object_context_logits"],
            out["moving_hand_logits"], out["stage_logits"], out["action_token_logits"],
        ])
        tensors.extend(out["embeddings"].values())
    if not all(torch.isfinite(t).all().item() for t in tensors):
        raise SystemExit("[FAIL] Program model forward produced non-finite tensors")

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    best = {"family_f1": 0.0, "tag_f1": 0.0, "stage_f1": 0.0}
    # The default training schedule is semantic-first and delays exact-stage
    # pressure for a few epochs.  This preflight is not testing that schedule;
    # it is testing whether the model/loss can memorize a tiny batch at all.
    # Run the loss in its fully stage-enabled phase, otherwise the stage gate is
    # mathematically inconsistent with the warmup schedule.
    overfit_epoch = int(cfg["training"].get("program_stage_start_epoch", 4)) + int(
        cfg["training"].get("program_stage_ramp_epochs", 8)
    )
    for _ in range(max(args.steps, 1)):
        opt.zero_grad(set_to_none=True)
        out = model(
            moved["emg_clip"],
            pose_features=moved.get("program_pose_features"),
            pose_action_features=moved.get("program_action_features"),
        )
        loss, _ = trainer._compute_loss(out, moved, epoch=overfit_epoch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        trainer._update_all_metric_memory(out, moved)
        m = _batch_metrics(out, moved)
        best = {k: max(best[k], m[k]) for k in best}
        if min(best.values()) >= args.min_overfit_f1:
            break

    result = {"metadata_audit": audit, "one_batch_overfit": best}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if min(best.values()) < args.min_overfit_f1:
        raise SystemExit(f"[FAIL] one-batch overfit gate failed: {best}")
    print("[OK] program_intent_v5 preflight passed")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
