"""Self-supervised encoder pretraining entry point (CPEP-lite SSL).

Wires a lightweight wrapper (encoder + `MaskedEnvelopeHead`) and the
`SSLTrainer`. Writes checkpoints under `ssl.save_dir` that the supervised
v6 trainer can consume via `training.pretrain_encoder`.

Data: reuses the existing train split. The masked-envelope objective uses raw
EMG, and the pose-guided objective aligns EMG subwindow embeddings to
pose-derived intent-state embeddings.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import get_dataloader
from data.label_generator import NUM_INTENT_STATE_TARGETS
from models.emg_encoder import EMGEncoder
from models.ssl_head import MaskedEnvelopeHead
from train.ssl_trainer import SSLTrainer


class SSLPretrainModel(nn.Module):
    """Encoder + envelope head + pose-state contrastive projections."""

    def __init__(
        self,
        encoder: EMGEncoder,
        ssl_head: MaskedEnvelopeHead,
        embed_dim: int,
        projection_dim: int = 128,
    ):
        super().__init__()
        self.encoder = encoder
        self.ssl_head = ssl_head
        self.emg_state_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, projection_dim),
        )
        self.pose_state_proj = nn.Sequential(
            nn.LayerNorm(NUM_INTENT_STATE_TARGETS),
            nn.Linear(NUM_INTENT_STATE_TARGETS, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, projection_dim),
        )

    def forward(self, emg: torch.Tensor) -> dict:
        tokens = self.encoder.forward_features(emg)["tokens"]
        pred = self.ssl_head(tokens)
        pooled = tokens.mean(dim=1)
        emg_state = self.emg_state_proj(pooled)
        return {"tokens": tokens, "pred": pred, "emg_state": emg_state}

    def pose_state_embedding(self, intent_state: torch.Tensor) -> torch.Tensor:
        return self.pose_state_proj(intent_state)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_float(cfg: dict, dotted: str) -> None:
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return
        cur = cur[part]
    try:
        value = float(cur)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{dotted} must be a float, got {cur!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{dotted} must be finite, got {cur!r}")


def main():
    parser = argparse.ArgumentParser(description="Masked-envelope + pose/state SSL pretraining")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = rank == 0

    num_visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if is_main:
        print(f"\n  CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}")
        print(f"  Visible GPUs (torch) : {num_visible_gpus}")
        print(f"  WORLD_SIZE           : {world_size}")

    if num_visible_gpus == 0:
        if world_size > 1:
            if is_main:
                print("\n  [ERROR] No CUDA GPUs visible but WORLD_SIZE > 1.")
            sys.exit(1)
        if is_main:
            print("\n  [INFO] No CUDA GPUs visible — falling back to CPU "
                  "(smoke-test mode).")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in (
        "ssl.learning_rate",
        "ssl.weight_decay",
        "ssl.warmup_ratio",
        "ssl.pose_guided_weight",
        "ssl.pose_contrastive_temperature",
    ):
        _require_float(cfg, key)

    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
        if num_visible_gpus > 0:
            torch.cuda.set_device(local_rank)

    data_cfg = cfg["data"]
    ssl_cfg = cfg.get("ssl", {})
    model_cfg = cfg.get("model", {})
    enc_cfg = dict(model_cfg.get("encoder", {}))

    if is_main:
        print(f"\n{'═'*62}")
        print("  EMG Intent Program Learning — CPEP-lite SSL pretraining")
        print(f"  Config : {args.config}  ({cfg.get('phase', '?')})")
        if world_size > 1:
            print(f"  DDP    : {world_size} GPUs")
        print(f"{'═'*62}")

    seed = int(ssl_cfg.get("seed", cfg.get("training", {}).get("seed", 42)))
    set_seed(seed + rank)

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if is_main:
        print(f"  Device: {device}")

    num_channels = int(data_cfg.get("num_channels", 16))
    embed_dim = int(enc_cfg.pop("embed_dim", 384))
    encoder = EMGEncoder(num_channels=num_channels, embed_dim=embed_dim, **enc_cfg)
    ssl_head_cfg = dict(ssl_cfg.get("head", {}))
    ssl_head = MaskedEnvelopeHead(
        embed_dim=embed_dim,
        num_channels=num_channels,
        hidden_dim=int(ssl_head_cfg.get("hidden_dim", 256)),
        dropout=float(ssl_head_cfg.get("dropout", 0.1)),
    )
    projection_dim = int(ssl_cfg.get("pose_projection_dim", 128))
    model = SSLPretrainModel(
        encoder,
        ssl_head,
        embed_dim=embed_dim,
        projection_dim=projection_dim,
    ).to(device)

    if is_main:
        total_params = sum(p.numel() for p in model.parameters())
        enc_params = sum(p.numel() for p in encoder.parameters())
        head_params = sum(p.numel() for p in ssl_head.parameters())
        print("\n  SSL model summary")
        print("  ─────────────────────────────────────────────────────")
        print(f"  Encoder params         : {enc_params:>12,}")
        print(f"  SSL head params        : {head_params:>12,}")
        print(f"  Total params           : {total_params:>12,}")
        print("  ─────────────────────────────────────────────────────")

    if world_size > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    batch_size = int(ssl_cfg.get("batch_size", cfg.get("training", {}).get("batch_size", 64)))
    num_workers = int(ssl_cfg.get("num_workers", cfg.get("training", {}).get("num_workers", 0)))
    if is_main:
        print(f"\n  Loading SSL (train split) dataset (mode={data_cfg.get('mode', 'real')}) ...")

    t_train = time.time()
    train_loader, train_sampler = get_dataloader(
        data_cfg, split="train", batch_size=batch_size,
        num_workers=num_workers, rank=rank, world_size=world_size,
    )
    if is_main:
        print(f"  Train loader ready in {time.time() - t_train:.1f}s "
              f"({len(train_loader.dataset):,} samples)")

    if len(train_loader.dataset) == 0:
        if is_main:
            print("\n  [ERROR] Training set is empty.")
        if world_size > 1:
            dist.destroy_process_group()
        sys.exit(1)

    trainer = SSLTrainer(
        model=model,
        train_loader=train_loader,
        cfg=cfg,
        device=device,
        rank=rank,
        world_size=world_size,
        train_sampler=train_sampler,
    )
    trainer.run()

    if world_size > 1:
        dist.destroy_process_group()

    if is_main:
        save_dir = trainer.save_dir
        print(f"\n  SSL checkpoints saved in: {save_dir}/")
        print("  To fine-tune, point `training.pretrain_encoder` in the main config to:")
        print(f"    {os.path.join(save_dir, 'final.pt')}\n")


if __name__ == "__main__":
    main()
