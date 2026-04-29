"""Preflight checks for primitive_v2 training.

Cheap default gates:
  * batch contains primitive targets with the expected shape;
  * primitive targets decode back to the emitted factor labels;
  * primitive model forward/loss tensors are finite.

Optional checkpoint gate:
  * with `--checkpoint`, run capped train-split evaluation and require a
    configurable minimum F1. This is useful after a short overfit/debug run.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.intent_primitives import NUM_PRIMITIVE_TARGETS, decode_factors_from_primitives
from data.vocab import PROGRAM_KEYS
from models.primitive_intent_model import PrimitiveEMGIntentModel
from scripts.evaluate import data_cfg_with_labeler, eval_split, load_checkpoint


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS": "fingers_label",
    "MOTION": "motion_label",
    "ACTIVITY": "activity_label",
}


def main():
    ap = argparse.ArgumentParser(description="Primitive-v2 preflight gates")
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
    prim = batch["primitive_targets"]
    if prim.shape[-1] != NUM_PRIMITIVE_TARGETS:
        raise SystemExit(f"[FAIL] primitive_targets last dim {prim.shape[-1]} != {NUM_PRIMITIVE_TARGETS}")
    flat = prim.reshape(-1, prim.shape[-1]).numpy()
    decoded = decode_factors_from_primitives(flat, thresholds=data_cfg.get("labeler_thresholds", {}))
    ok = []
    for key in PROGRAM_KEYS:
        ref = batch[FACTOR_LABEL_KEYS[key]].reshape(-1).numpy()
        agree = float((decoded[key] == ref).mean())
        ok.append(agree)
        print(f"  primitive decode agreement {key:<9s}: {agree:.4f}")
    if min(ok) < 0.999:
        raise SystemExit("[FAIL] primitive targets do not decode to emitted labels")

    model = PrimitiveEMGIntentModel(cfg)
    with torch.no_grad():
        out = model(batch["emg_clip"])
    tensors = [out["primitive_state"], out["primitive_logvar"], out["intent_state"]]
    tensors += [out["logits"][k] for k in PROGRAM_KEYS]
    if not all(torch.isfinite(t).all().item() for t in tensors):
        raise SystemExit("[FAIL] primitive model forward produced non-finite tensor")
    print("  primitive model forward: finite")

    if args.checkpoint:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = PrimitiveEMGIntentModel(cfg).to(device)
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

    print("[OK] primitive preflight gates passed")


if __name__ == "__main__":
    main()
