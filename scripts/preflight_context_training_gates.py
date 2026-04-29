"""Hard overfit gate for calibrated_context_v1.

The fastest way to catch a broken objective/model wiring is to force the model
to memorize a tiny single-session batch. If this fails, a long held-out run is
not scientifically useful.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.vocab import PROGRAM_KEYS, VOCAB
from models.hierarchical_intent_model import HierarchicalIntentModel
from scripts.evaluate import data_cfg_with_labeler


FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS": "fingers_label",
    "MOTION": "motion_label",
    "ACTIVITY": "activity_label",
}


def _macro_f1(pred: np.ndarray, ref: np.ndarray, num_classes: int) -> float:
    vals = []
    for cls in range(num_classes):
        tp = int(((pred == cls) & (ref == cls)).sum())
        fp = int(((pred == cls) & (ref != cls)).sum())
        fn = int(((pred != cls) & (ref == cls)).sum())
        if tp + fp + fn == 0:
            continue
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        vals.append(0.0 if p + r == 0.0 else 2.0 * p * r / (p + r))
    return float(np.mean(vals)) if vals else 0.0


def _batch_f1(out: Dict[str, object], batch: Dict[str, torch.Tensor]) -> float:
    vals = []
    mask = batch.get("window_mask")
    mask_np = mask.reshape(-1).cpu().numpy().astype(bool) if torch.is_tensor(mask) else None
    logits = out["logits"]  # type: ignore[index]
    for key in PROGRAM_KEYS:
        pred = logits[key].argmax(dim=-1).detach().cpu().reshape(-1).numpy()  # type: ignore[index]
        ref = batch[FACTOR_LABEL_KEYS[key]].detach().cpu().reshape(-1).numpy()
        if mask_np is not None:
            pred = pred[mask_np]
            ref = ref[mask_np]
        vals.append(_macro_f1(pred.astype(np.int64), ref.astype(np.int64), len(VOCAB[key])))
    return float(np.mean(vals))


def _loss(out: Dict[str, object], batch: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    losses = []
    mask = batch.get("window_mask")
    mask_t = mask.reshape(-1).bool().to(device) if torch.is_tensor(mask) else None
    logits = out["logits"]  # type: ignore[index]
    for key in PROGRAM_KEYS:
        logit = logits[key]  # type: ignore[index]
        ref = batch[FACTOR_LABEL_KEYS[key]].to(device).long()
        if logit.dim() == 3:
            logit = logit.reshape(-1, logit.shape[-1])
            ref = ref.reshape(-1)
            if mask_t is not None:
                logit = logit[mask_t]
                ref = ref[mask_t]
        losses.append(F.cross_entropy(logit, ref))
    state = out.get("intent_state_v3")
    if torch.is_tensor(state) and "intent_state_v3" in batch:
        target = batch["intent_state_v3"].to(device).float()
        losses.append(0.25 * F.smooth_l1_loss(state.float(), target, beta=0.05))
    return torch.stack(losses).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description="calibrated_context_v1 hard training gates")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-f1", type=float, default=None)
    ap.add_argument("--out", default="checkpoints/intent_v7/hard_gate_preflight.json")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg.get("training", {})
    min_f1 = float(args.min_f1 if args.min_f1 is not None else train_cfg.get("min_one_session_overfit_f1", 0.95))
    data_cfg = data_cfg_with_labeler(cfg)
    loader, _ = get_dataloader(data_cfg, split="train", batch_size=args.batch_size, num_workers=0)
    ds = loader.dataset
    session_idx = ds.session_index_array() if hasattr(ds, "session_index_array") else None
    if session_idx is None or session_idx.size == 0:
        raise SystemExit("[FAIL] dataset does not expose session indices for hard gate")
    chosen = None
    for sid in np.unique(session_idx):
        idx = np.flatnonzero(session_idx == sid)
        if idx.size >= args.batch_size:
            chosen = idx[:args.batch_size]
            break
    if chosen is None:
        chosen = np.arange(min(args.batch_size, len(ds)))
    batch = loader.collate_fn([ds[int(i)] for i in chosen])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HierarchicalIntentModel(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    emg = batch["emg_clip"].to(device)
    best_f1 = 0.0
    best_step = 0
    model.train()
    for step in range(1, args.steps + 1):
        optim.zero_grad(set_to_none=True)
        out = model(emg)
        loss = _loss(out, batch, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                f1 = _batch_f1(model(emg), batch)
            model.train()
            if f1 > best_f1:
                best_f1, best_step = f1, step
            print(f"  hard-gate step {step:4d}/{args.steps} loss={float(loss.item()):.4f} f1={f1:.3f} best={best_f1:.3f}")
            if best_f1 >= min_f1:
                break

    result = {
        "best_f1": float(best_f1),
        "best_step": int(best_step),
        "min_required_f1": float(min_f1),
        "num_clips": int(len(chosen)),
        "device": str(device),
        "passed": bool(best_f1 >= min_f1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(f"[FAIL] one-session overfit F1 {best_f1:.3f} < {min_f1:.3f}; wrote {args.out}")
    print(f"[OK] one-session overfit gate passed: {best_f1:.3f} >= {min_f1:.3f}")


if __name__ == "__main__":
    main()
