"""Diagnostic: quantify the label ceiling for the robust_v1 intent task.

Two tests, both cheap:

(1) Clean-pose MLP sanity check.
    Train a 2-layer MLP on the 13-D robust intent state computed from
    ground-truth pose, predict the 4 hard primary factor labels. Because the
    robust_v1 labeler is a deterministic function of this state the MLP should
    recover ≈100% F1. If it does not, something is broken in the label
    derivation or in the feature computation.

(2) Pose-noise label-flip probe.
    Perturb the normalized pose with Gaussian noise of increasing sigma,
    re-derive the factor labels, and compare to clean labels. Reports
    the per-factor agreement rate as a function of sigma. This is the
    **empirical label-noise ceiling** imposed by the deterministic labeler
    on any model whose pose predictions have that noise level — i.e. the
    F1 a perfect-MAE(sigma) pose-regression model would achieve at best.

Run:
    python scripts/diagnose_label_ceiling.py --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.label_generator import SessionCalibration, derive_factors_batch, normalize_pose
from data.vocab import PROGRAM_KEYS, VOCAB

FACTOR_LABEL_KEYS = {
    "HANDSHAPE": "handshape_label",
    "FINGERS": "fingers_label",
    "MOTION": "motion_label",
    "ACTIVITY": "activity_label",
}


def extract_dataset(loader, window_sec: float, max_samples: int) -> tuple[np.ndarray, dict]:
    X, labels = [], {k: [] for k in PROGRAM_KEYS}
    n = 0
    for batch in loader:
        state = batch["intent_state_targets"].float().cpu().numpy()
        B = state.shape[0]
        X.append(state)
        for key in PROGRAM_KEYS:
            labels[key].append(batch[FACTOR_LABEL_KEYS[key]].cpu().numpy())
        n += B
        if n >= max_samples:
            break
    X = np.concatenate(X, axis=0)[:max_samples]
    labels = {k: np.concatenate(v)[:X.shape[0]] for k, v in labels.items()}
    return X, labels


class FactorMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: dict):
        super().__init__()
        hidden = 256
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.heads = nn.ModuleDict({k: nn.Linear(hidden, n) for k, n in num_classes.items()})

    def forward(self, x):
        h = self.backbone(x)
        return {k: head(h) for k, head in self.heads.items()}


def train_mlp(X_train, y_train, X_val, y_val, device: str, epochs: int = 10, batch_size: int = 512):
    model = FactorMLP(X_train.shape[1], {k: len(VOCAB[k]) for k in PROGRAM_KEYS}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    X_tr = torch.from_numpy(X_train).to(device)
    y_tr = {k: torch.from_numpy(v).long().to(device) for k, v in y_train.items()}
    N = X_tr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            logits = model(X_tr[idx])
            loss = sum(F.cross_entropy(logits[k], y_tr[k][idx]) for k in PROGRAM_KEYS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_val).to(device))
    preds = {k: logits[k].argmax(-1).cpu().numpy() for k in PROGRAM_KEYS}
    return preds


def noise_flip_probe(pose_batch: np.ndarray, calibs, labels_clean: dict, window_sec: float, sigmas=(0.02, 0.05, 0.10, 0.15, 0.20, 0.27)) -> dict:
    """Add Gaussian noise (in NORMALIZED pose space) to GT pose; re-derive labels."""
    results = {}
    # Pre-normalize
    normed_batch = np.stack(
        [normalize_pose(pose_batch[i], calibs[i]) for i in range(pose_batch.shape[0])]
    )  # (B, T, 20)
    denom_batch = np.stack([c.denom() for c in calibs])  # (B, 20)
    p5_batch = np.stack([c.p5 for c in calibs])          # (B, 20)
    for sigma in sigmas:
        rng = np.random.default_rng(42)
        noisy_normed = np.clip(normed_batch + rng.normal(0, sigma, normed_batch.shape).astype(np.float32), 0.0, 1.0)
        # Unnormalize so we can feed back to the same API
        noisy_raw = noisy_normed * denom_batch[:, None, :] + p5_batch[:, None, :]
        labels_noisy = derive_factors_batch(noisy_raw, calibs, window_sec=window_sec)
        per_factor = {}
        for k in PROGRAM_KEYS:
            agree = float((labels_noisy[k] == labels_clean[k]).mean())
            per_factor[k] = agree
        results[sigma] = per_factor
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--samples", type=int, default=50000, help="max windows to extract")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    window_sec = float(data_cfg.get("window_sec", 1.0))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Window: {window_sec}s")

    t0 = time.time()
    loader, _ = get_dataloader(data_cfg, split="train", batch_size=256, num_workers=4)
    print(f"Train loader: {len(loader.dataset):,} windows (extracting up to {args.samples:,})")

    X, labels = extract_dataset(loader, window_sec, args.samples)
    print(f"Extracted {X.shape[0]:,} windows in {time.time() - t0:.1f}s; feature dim = {X.shape[1]}")

    # Report class distribution for reference
    print("\nClass distribution (extracted):")
    for k in PROGRAM_KEYS:
        c = Counter(labels[k].tolist())
        total = sum(c.values())
        names = VOCAB[k]
        dist = "  ".join(f"{names[i]}={c.get(i, 0)/total:.2f}" for i in range(len(names)))
        print(f"  {k:10s} {dist}")

    # --- Test 1: Clean-feature MLP ceiling
    N = X.shape[0]
    n_val = int(args.val_frac * N)
    perm = np.random.default_rng(0).permutation(N)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr = {k: labels[k][tr_idx] for k in PROGRAM_KEYS}
    y_val = {k: labels[k][val_idx] for k in PROGRAM_KEYS}

    print(f"\n[Test 1] MLP on clean labeler features ({X_tr.shape[0]:,} train / {X_val.shape[0]:,} val)")
    preds = train_mlp(X_tr, y_tr, X_val, y_val, device, epochs=args.epochs)
    print("  MLP F1 (macro) per factor on validation:")
    f1s = []
    for k in PROGRAM_KEYS:
        f1 = f1_score(y_val[k], preds[k], average="macro", zero_division=0)
        acc = float((preds[k] == y_val[k]).mean())
        f1s.append(f1)
        print(f"    {k:10s} F1={f1:.3f}  acc={acc:.3f}")
    print(f"  Mean F1 (all 4 primary factors): {np.mean(f1s):.3f}")

    # --- Test 2: Noise-flip probe
    print("\n[Test 2] Label agreement under Gaussian pose noise (sigma in normalized units)")
    # Sample a bounded subset for the probe — labeler is python-loop bound.
    probe_size = min(5000, X.shape[0])
    sub = np.random.default_rng(1).permutation(X.shape[0])[:probe_size]

    # Need raw pose + calibs — re-extract from the loader (cheap to just iterate again here)
    pose_list, calib_list, clean_labels = [], [], {k: [] for k in PROGRAM_KEYS}
    collected = 0
    for batch in loader:
        pose = batch["pose_target"].permute(0, 2, 1).cpu().numpy()
        p5 = batch["pose_p5"].cpu().numpy()
        p95 = batch["pose_p95"].cpu().numpy()
        B = pose.shape[0]
        for i in range(B):
            if collected >= probe_size:
                break
            pose_list.append(pose[i])
            calib_list.append(SessionCalibration(p5=p5[i].astype(np.float32), p95=p95[i].astype(np.float32)))
            collected += 1
        for k in PROGRAM_KEYS:
            clean_labels[k].append(batch[FACTOR_LABEL_KEYS[k]].cpu().numpy())
        if collected >= probe_size:
            break

    pose_arr = np.stack(pose_list[:probe_size])
    clean = {k: np.concatenate(clean_labels[k])[:probe_size] for k in PROGRAM_KEYS}
    agree = noise_flip_probe(pose_arr, calib_list[:probe_size], clean, window_sec)
    header = "sigma  " + "  ".join(f"{k[:5]:>6s}" for k in PROGRAM_KEYS) + "   MeanPrimary"
    print(f"  {header}")
    for s, per in agree.items():
        row = [f"{s:.3f}"] + [f"{per[k]:.3f}" for k in PROGRAM_KEYS]
        row.append(f"{np.mean([per[k] for k in PROGRAM_KEYS]):.3f}")
        print("  " + "  ".join(row))

    print("\nInterpretation:")
    print("  [Test 1] If all per-factor F1 > 0.92, labels are well-defined given the 13-D robust state.")
    print("  [Test 2] Agreement at sigma≈0.05 is the preflight robustness check used by the job.")


if __name__ == "__main__":
    main()
