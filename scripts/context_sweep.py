"""Cheap context-length sweep preflight for calibrated_context_v1.

This does not train five models. It verifies that each planned context length
builds a valid sequence dataset/model pair and reports the resulting number of
subwindows. Real F1 context selection should be done with short capped training
runs, but this catches shape/indexing failures before a long SLURM job.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from models.hierarchical_intent_model import HierarchicalIntentModel
from scripts.evaluate import data_cfg_with_labeler


def main() -> None:
    ap = argparse.ArgumentParser(description="calibrated_context_v1 context sweep preflight")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/intent_v7/context_sweep_preflight.json")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        base = yaml.safe_load(f)
    contexts = list(base.get("data", {}).get("context_sweep_sec", [base.get("data", {}).get("clip_sec", 4.0)]))
    rows = []
    for clip_sec in contexts:
        cfg = copy.deepcopy(base)
        cfg["data"]["clip_sec"] = float(clip_sec)
        cfg["data"]["sequence_training"] = True
        data_cfg = data_cfg_with_labeler(cfg)
        loader, _ = get_dataloader(
            data_cfg,
            split="train",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        batch = next(iter(loader))
        model = HierarchicalIntentModel(cfg)
        with torch.no_grad():
            out = model(batch["emg_clip"])
        rows.append({
            "clip_sec": float(clip_sec),
            "dataset_clips": int(len(loader.dataset)),
            "num_subwindows": int(model.num_subwindows),
            "emg_shape": list(batch["emg_clip"].shape),
            "logit_shapes": {k: list(v.shape) for k, v in out["logits"].items()},
            "state_shape": list(out["intent_state_v3"].shape),
        })
        print(
            f"  context={float(clip_sec):>4.1f}s  "
            f"clips={len(loader.dataset):,}  "
            f"subwindows={model.num_subwindows}  "
            f"emg={tuple(batch['emg_clip'].shape)}"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"contexts": rows}, indent=2), encoding="utf-8")
    print(f"[OK] context sweep preflight written: {args.out}")


if __name__ == "__main__":
    main()
