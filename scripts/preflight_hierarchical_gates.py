"""Preflight checks for hier_intent_v1 training.

Cheap gates:
  * batch contains 24-D hierarchical intent state;
  * hierarchical state decodes exactly to emitted public labels;
  * direction labels/masks are consistent with MOTION/ACTIVITY;
  * model forward tensors are finite.

Optional checkpoint gate:
  * with `--checkpoint`, run capped train-split evaluation and require a
    configurable minimum F1 before launching a long run.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.intent_hierarchy import (
    DIRECTION_EXTEND,
    DIRECTION_FLEX,
    NUM_HIER_INTENT_TARGETS,
    decode_hierarchical_factors,
)
from data.vocab import FACTOR2IDX, PROGRAM_KEYS
from models.hierarchical_intent_model import HierarchicalIntentModel
from scripts.evaluate import data_cfg_with_labeler, eval_split, load_checkpoint


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS": "fingers_label",
    "MOTION": "motion_label",
    "ACTIVITY": "activity_label",
}


def main():
    ap = argparse.ArgumentParser(description="hier_intent_v1 preflight gates")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--max-eval-batches", type=int, default=20)
    ap.add_argument("--min-train-f1", type=float, default=0.80)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = data_cfg_with_labeler(cfg)
    loader, _ = get_dataloader(data_cfg, split="train", batch_size=args.batch_size, num_workers=args.num_workers)
    batch = next(iter(loader))

    state = batch["intent_state_v3"]
    if state.shape[-1] != NUM_HIER_INTENT_TARGETS:
        raise SystemExit(f"[FAIL] intent_state_v3 last dim {state.shape[-1]} != {NUM_HIER_INTENT_TARGETS}")
    flat = state.reshape(-1, state.shape[-1]).numpy()
    decoded = decode_hierarchical_factors(flat, thresholds=data_cfg.get("labeler_thresholds", {}))
    agreements = []
    for key in PROGRAM_KEYS:
        ref = batch[FACTOR_LABEL_KEYS[key]].reshape(-1).numpy()
        agree = float((decoded[key] == ref).mean())
        agreements.append(agree)
        print(f"  hierarchical decode agreement {key:<9s}: {agree:.4f}")
    if min(agreements) < 0.999:
        raise SystemExit("[FAIL] hierarchical state does not decode to emitted labels")

    activity = batch["activity_label"].reshape(-1)
    motion = batch["motion_label"].reshape(-1)
    dlabel = batch["direction_label"].reshape(-1)
    dmask = batch["direction_mask"].reshape(-1).bool()
    stable = activity == FACTOR2IDX["ACTIVITY"]["stable"]
    moving = activity == FACTOR2IDX["ACTIVITY"]["moving"]
    hold = motion == FACTOR2IDX["MOTION"]["hold"]
    if not torch.equal(stable, hold):
        raise SystemExit("[FAIL] MOTION=hold is not exactly ACTIVITY=stable")
    if not torch.equal(dmask, moving):
        raise SystemExit("[FAIL] direction_mask is not exactly ACTIVITY=moving")
    extend = motion == FACTOR2IDX["MOTION"]["extend"]
    flex = motion == FACTOR2IDX["MOTION"]["flex"]
    if bool((extend & (dlabel != DIRECTION_EXTEND)).any()) or bool((flex & (dlabel != DIRECTION_FLEX)).any()):
        raise SystemExit("[FAIL] direction labels disagree with moving MOTION labels")
    print("  hierarchy composition: MOTION/ACTIVITY/direction are consistent")

    model = HierarchicalIntentModel(cfg)
    with torch.no_grad():
        out = model(batch["emg_clip"])
    tensors = [out["intent_state_v3"], out["intent_state"], out["direction_logits"]]
    tensors += [out["logits"][k] for k in PROGRAM_KEYS]
    tensors += [out["factor_embeddings"][k] for k in PROGRAM_KEYS]
    if not all(torch.isfinite(t).all().item() for t in tensors):
        raise SystemExit("[FAIL] hierarchical model forward produced non-finite tensor")
    print("  hierarchical model forward: finite")

    if args.checkpoint:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = HierarchicalIntentModel(cfg).to(device)
        load_checkpoint(model, args.checkpoint, device, use_ema=True)
        loader, _ = get_dataloader(data_cfg, split="train", batch_size=args.batch_size, num_workers=args.num_workers)
        result = eval_split(
            model,
            loader,
            "train",
            device,
            use_amp=device == "cuda",
            max_batches=args.max_eval_batches,
            mean_f1_exclude=set(),
        )
        f1 = float(result["mean_f1"])
        print(f"  capped train F1: {f1:.4f}")
        if f1 < args.min_train_f1:
            raise SystemExit(f"[FAIL] capped train F1 {f1:.4f} < {args.min_train_f1:.4f}")

    print("[OK] hier_intent_v1 preflight gates passed")


if __name__ == "__main__":
    main()
