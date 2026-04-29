"""Self-supervised pretraining for the EMG encoder (v6 SSL).

Single-objective loop: masked-span envelope reconstruction. See
`models.ssl_head` for the head and masking utilities.

Produces a checkpoint with only `encoder` state so the supervised v6
Trainer can initialize from it via `training.pretrain_encoder` in its
config.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Mapping

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from models.ssl_head import (
    MaskedEnvelopeHead,
    compute_envelope_target,
    span_mask_emg,
    token_mask_from_sample_mask,
)


class SSLTrainer:
    """Masked-envelope reconstruction pretraining loop.

    Expects a model exposing:
      * `encoder: nn.Module` with `forward(emg) -> tokens (B, T', D)` OR
        `forward_features(emg) -> {"tokens": ...}`
      * `ssl_head: MaskedEnvelopeHead`

    Any `nn.Module` wrapping those two attributes (e.g. the
    `SSLPretrainModel` in scripts/pretrain_ssl.py) is fine; DDP wrapping
    is also supported.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        cfg: Mapping[str, Any],
        device: str = "cpu",
        rank: int = 0,
        world_size: int = 1,
        train_sampler=None,
    ):
        self.model = model
        self.raw_model = model.module if hasattr(model, "module") else model
        self.train_loader = train_loader
        self.cfg = dict(cfg)
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.train_sampler = train_sampler

        ssl_cfg = dict(cfg.get("ssl", cfg.get("training", {})))
        data_cfg = dict(cfg.get("data", {}))

        self.save_dir = ssl_cfg.get("save_dir", "checkpoints/ssl_pretrain")
        self.epochs = int(ssl_cfg.get("epochs", 20))
        self.grad_clip = float(ssl_cfg.get("grad_clip", 1.0))
        self.grad_accum_steps = max(int(ssl_cfg.get("grad_accum_steps", 1)), 1)
        self.nonfinite_patience = int(ssl_cfg.get("nonfinite_patience", 3))
        self.max_train_batches_per_epoch = int(ssl_cfg.get("max_train_batches_per_epoch", 0))
        self.log_every_steps = int(ssl_cfg.get("log_every_steps", 250))

        # Masking config.
        self.mask_prob = float(ssl_cfg.get("mask_prob", 0.15))
        self.mask_span_sec = float(ssl_cfg.get("mask_span_sec", 0.04))
        self.emg_fs = float(data_cfg.get("sample_rate", 2000.0))
        self.samples_per_token = int(ssl_cfg.get(
            "samples_per_token",
            int(round(self.emg_fs / 50.0)),  # encoder produces 50Hz tokens
        ))
        self.mask_span_samples = max(
            int(round(self.mask_span_sec * self.emg_fs)),
            self.samples_per_token,
        )
        self.pose_guided_weight = float(ssl_cfg.get("pose_guided_weight", 0.0))
        self.pose_contrastive_temperature = float(ssl_cfg.get("pose_contrastive_temperature", 0.10))
        self.pose_guided_subwindows = bool(ssl_cfg.get("pose_guided_subwindows", True))
        self.clip_sec = float(data_cfg.get("clip_sec", data_cfg.get("window_sec", 1.0)))
        self.subwindow_sec = float(data_cfg.get("subwindow_sec", data_cfg.get("window_sec", 1.0)))
        self.subwindow_stride_sec = float(data_cfg.get("subwindow_stride_sec", data_cfg.get("stride_sec", 0.5)))

        self.use_amp = ("cuda" in str(device)) and torch.cuda.is_available()
        amp_dtype_name = str(ssl_cfg.get("amp_dtype", "bfloat16")).lower()
        self.amp_dtype = torch.bfloat16 if amp_dtype_name in ("bf16", "bfloat16") else torch.float16
        self.scaler = (
            None
            if (self.amp_dtype is torch.bfloat16 or not self.use_amp)
            else torch.amp.GradScaler("cuda")
        )

        os.makedirs(self.save_dir, exist_ok=True)

        base_lr = float(ssl_cfg.get("learning_rate", 3e-4))
        weight_decay = float(ssl_cfg.get("weight_decay", 1e-2))
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(params, lr=base_lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)

        train_batches = len(train_loader)
        if self.max_train_batches_per_epoch > 0:
            train_batches = min(train_batches, self.max_train_batches_per_epoch)
        self.train_batches_per_epoch = max(int(train_batches), 1)
        steps_per_epoch = max(math.ceil(self.train_batches_per_epoch / self.grad_accum_steps), 1)
        total_steps = max(self.epochs * steps_per_epoch, 1)
        warmup_steps = max(int(total_steps * float(ssl_cfg.get("warmup_ratio", 0.05))), 1)
        cosine_steps = max(total_steps - warmup_steps, 1)
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(self.optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps),
                CosineAnnealingLR(self.optimizer, T_max=cosine_steps, eta_min=1e-6),
            ],
            milestones=[warmup_steps],
        )

        self.current_epoch = 1
        self.start_epoch = 1
        self.history: List[dict] = []

    # ------------------------------------------------------------------- ddp
    def _sync_any_true(self, flag: bool) -> bool:
        if self.world_size <= 1:
            return flag
        t = torch.tensor([int(flag)], dtype=torch.int32, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item())

    # --------------------------------------------------------------- forward
    def _encoder_tokens(self, emg: torch.Tensor) -> torch.Tensor:
        enc = self.raw_model.encoder
        if hasattr(enc, "forward_features"):
            return enc.forward_features(emg)["tokens"]
        return enc(emg)

    def _ssl_loss(self, batch: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
        emg_key = "emg_clip" if "emg_clip" in batch else "emg"
        emg_in = batch[emg_key].to(self.device, non_blocking=True)
        masked_emg, sample_mask = span_mask_emg(
            emg_in, mask_prob=self.mask_prob, span_samples=self.mask_span_samples
        )
        # Route masked EMG through the wrapper so DDP sees the encoder
        # used via the DDP-registered module (avoids unused-param issues).
        out = self.model(masked_emg)
        tokens = out["tokens"]
        pred = out["pred"]  # (B, T', C)

        B, T_tok, C_pred = pred.shape
        target = compute_envelope_target(
            emg_in, samples_per_token=self.samples_per_token, num_tokens=T_tok
        )
        tok_mask = token_mask_from_sample_mask(
            sample_mask, samples_per_token=self.samples_per_token, num_tokens=T_tok,
        ).to(pred.dtype)  # (B, T')
        mask_sum = tok_mask.sum().clamp_min(1.0)

        diff_sq = (pred.float() - target.float()).pow(2).mean(dim=-1)  # (B, T')
        envelope_loss = (diff_sq * tok_mask.float()).sum() / mask_sum
        pose_loss = envelope_loss.new_zeros(())
        if (
            self.pose_guided_weight > 0.0
            and "intent_state_targets" in batch
            and hasattr(self.raw_model, "pose_state_embedding")
        ):
            intent_state = batch["intent_state_targets"].to(self.device, non_blocking=True).float()
            if self.pose_guided_subwindows and intent_state.dim() == 3:
                nwin = int(intent_state.shape[1])
                centers = (torch.arange(T_tok, device=tokens.device, dtype=torch.float32) + 0.5)
                centers = centers / max(T_tok, 1) * float(self.clip_sec)
                emg_states = []
                for wi in range(nwin):
                    start = wi * float(self.subwindow_stride_sec)
                    end = start + float(self.subwindow_sec)
                    m = (centers >= start) & (centers < end)
                    if not bool(m.any()):
                        nearest = torch.argmin((centers - (start + 0.5 * self.subwindow_sec)).abs())
                        m = torch.zeros_like(centers, dtype=torch.bool)
                        m[nearest] = True
                    emg_states.append(tokens[:, m, :].mean(dim=1))
                emg_state = torch.stack(emg_states, dim=1)
                emg_proj = self.raw_model.emg_state_proj(emg_state).float()
                pose_proj = self.raw_model.pose_state_embedding(intent_state).float()
                emg_z = F.normalize(emg_proj, dim=-1).reshape(-1, emg_proj.shape[-1])
                pose_z = F.normalize(pose_proj, dim=-1).reshape(-1, pose_proj.shape[-1])
            else:
                if intent_state.dim() == 3:
                    intent_state = intent_state.mean(dim=1)
                emg_z = F.normalize(out["emg_state"].float(), dim=-1)
                pose_z = F.normalize(self.raw_model.pose_state_embedding(intent_state).float(), dim=-1)
            logits = emg_z @ pose_z.t()
            logits = logits / max(self.pose_contrastive_temperature, 1e-4)
            labels = torch.arange(logits.shape[0], device=logits.device)
            pose_loss = 0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.t(), labels)
            )
        loss = envelope_loss + self.pose_guided_weight * pose_loss
        return {
            "loss": loss,
            "envelope_loss": envelope_loss,
            "pose_guided_loss": pose_loss,
            "tokens": tokens,
            "masked_tokens": int(mask_sum.item()),
        }

    # ------------------------------------------------------------- checkpoint
    def save_checkpoint(self, tag: str, epoch: int, metrics: Mapping[str, Any]) -> str:
        if self.rank != 0:
            return ""
        path = os.path.join(self.save_dir, f"{tag}.pt")
        payload: Dict[str, Any] = {
            "epoch": epoch,
            "metrics": dict(metrics),
            "encoder": self.raw_model.encoder.state_dict(),
            "ssl_head": self.raw_model.ssl_head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
        }
        torch.save(payload, path)
        print(f"  Saved -> {path}  (epoch={epoch}, loss={metrics.get('loss', 0.0):.4f})")
        return path

    # ---------------------------------------------------------------- train
    def _train_epoch(self, epoch: int) -> Dict[str, Any]:
        self.model.train()

        n_steps = 0
        skipped_nonfinite = 0
        unstable = False
        micro_steps = 0
        accum = self.grad_accum_steps

        sum_loss = 0.0
        sum_envelope = 0.0
        sum_pose = 0.0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_steps = 0
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        loader_len = self.train_batches_per_epoch
        for step, batch in enumerate(self.train_loader, start=1):
            if step > loader_len:
                break
            emg_key = "emg_clip" if "emg_clip" in batch else "emg"
            emg = batch[emg_key].to(self.device, non_blocking=True)

            bad_input = not torch.isfinite(emg).all().item()
            if self._sync_any_true(bad_input):
                skipped_nonfinite += 1
                self.optimizer.zero_grad(set_to_none=True)
                micro_steps = 0
                if skipped_nonfinite >= self.nonfinite_patience:
                    unstable = True
                    break
                continue

            micro_steps += 1
            is_accum_step = (micro_steps == accum) or (step == loader_len)
            divisor = micro_steps if is_accum_step else accum

            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    ssl_out = self._ssl_loss(batch)
            else:
                ssl_out = self._ssl_loss(batch)
            loss_val = ssl_out["loss"]

            if self._sync_any_true(not torch.isfinite(loss_val).all().item()):
                skipped_nonfinite += 1
                self.optimizer.zero_grad(set_to_none=True)
                micro_steps = 0
                if skipped_nonfinite >= self.nonfinite_patience:
                    unstable = True
                    break
                continue

            loss = loss_val / divisor
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if is_accum_step:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, self.grad_clip)
                grad_norm_val = float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm)
                if self._sync_any_true(not math.isfinite(grad_norm_val)):
                    skipped_nonfinite += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    micro_steps = 0
                    if skipped_nonfinite >= self.nonfinite_patience:
                        unstable = True
                        break
                    continue
                grad_norm_sum += grad_norm_val
                grad_norm_max = max(grad_norm_max, grad_norm_val)
                grad_norm_steps += 1

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                micro_steps = 0

            sum_loss += float(loss_val.detach().item())
            sum_envelope += float(ssl_out["envelope_loss"].detach().item())
            sum_pose += float(ssl_out["pose_guided_loss"].detach().item())
            n_steps += 1
            if self.rank == 0 and self.log_every_steps > 0 and step % self.log_every_steps == 0:
                elapsed = time.time() - t0
                rate = elapsed / max(step, 1)
                remaining = max(loader_len - step, 0) * rate
                print(
                    f"    SSL step {step:5d}/{loader_len}  "
                    f"loss={sum_loss / max(n_steps, 1):.4f}  "
                    f"~{remaining / 60.0:.1f}m remaining",
                    flush=True,
                )

        elapsed = time.time() - t0
        if self.world_size > 1:
            stats = torch.tensor(
                [sum_loss, float(n_steps), float(skipped_nonfinite),
                 sum_envelope, sum_pose,
                 grad_norm_sum, grad_norm_max, float(grad_norm_steps)],
                dtype=torch.float64, device=self.device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            sum_loss = float(stats[0].item())
            n_steps = max(int(stats[1].item()), 1)
            skipped_nonfinite = int(stats[2].item())
            sum_envelope = float(stats[3].item())
            sum_pose = float(stats[4].item())
            grad_norm_sum = float(stats[5].item())
            grad_norm_max = max(grad_norm_max, float(stats[6].item()))
            grad_norm_steps = max(int(stats[7].item()), 1)
            unstable = self._sync_any_true(unstable)

        n = max(n_steps, 1)
        return {
            "epoch": epoch,
            "loss": sum_loss / n,
            "envelope_loss": sum_envelope / n,
            "pose_guided_loss": sum_pose / n,
            "lr": self.scheduler.get_last_lr()[0],
            "time_s": elapsed,
            "skipped_nonfinite": skipped_nonfinite,
            "grad_norm_mean": grad_norm_sum / max(grad_norm_steps, 1),
            "grad_norm_max": grad_norm_max,
            "unstable": bool(unstable),
        }

    # ------------------------------------------------------------------ run
    def run(self):
        if self.rank == 0:
            print(f"\n{'='*62}")
            print("  SSL pretraining: masked-envelope + pose/state contrastive alignment")
            print(f"  Device           : {self.device}")
            print(f"  AMP              : {self.use_amp} ({self.amp_dtype})")
            print(f"  Epochs           : {self.epochs}")
            print(f"  Mask prob        : {self.mask_prob}")
            print(f"  Pose contrastive : weight={self.pose_guided_weight:.2f} subwindows={self.pose_guided_subwindows}")
            print(f"  Span (samples)   : {self.mask_span_samples}  "
                  f"(~{self.mask_span_sec*1000:.0f} ms)")
            print(f"  Samples / token  : {self.samples_per_token}")
            print(f"  Pose-guided wt   : {self.pose_guided_weight}")
            print(f"  Train steps      : {self.train_batches_per_epoch} / epoch / GPU"
                  + (f" (capped from {len(self.train_loader)})" if self.max_train_batches_per_epoch > 0 else ""))
            print(f"  Save dir         : {self.save_dir}")
            print(f"{'='*62}\n")

        for epoch in range(self.start_epoch, self.epochs + 1):
            self.current_epoch = epoch
            if self.train_sampler is not None and hasattr(self.train_sampler, "set_epoch"):
                self.train_sampler.set_epoch(epoch)

            metrics = self._train_epoch(epoch)
            self.history.append(metrics)

            if self.rank == 0:
                skip_txt = (
                    f"  skipped={metrics['skipped_nonfinite']}"
                    if metrics.get("skipped_nonfinite", 0) > 0 else ""
                )
                print(
                    f"SSL {epoch:3d}/{self.epochs}  "
                    f"loss={metrics['loss']:.4f}  "
                    f"env={metrics.get('envelope_loss', 0.0):.4f}  "
                    f"poseNCE={metrics.get('pose_guided_loss', 0.0):.4f}  "
                    f"lr={metrics['lr']:.2e}  "
                    f"gmean={metrics['grad_norm_mean']:.2f}  gmax={metrics['grad_norm_max']:.2f}  "
                    f"({metrics['time_s']:.0f}s){skip_txt}"
                )
                self.save_checkpoint("latest", epoch, metrics)

            if metrics.get("unstable"):
                if self.rank == 0:
                    print("  Stopping: unstable/non-finite SSL training.")
                break

        if self.rank == 0:
            self.save_checkpoint("final", self.current_epoch, self.history[-1] if self.history else {})
            history_path = os.path.join(self.save_dir, "ssl_history.json")
            with open(history_path, "w") as fp:
                json.dump(self.history, fp, indent=2)
            print(f"\n{'='*62}")
            print("  SSL pretraining complete.")
            print(f"  Checkpoints       : {self.save_dir}/")
            print(f"  History           : {history_path}")
            print(f"{'='*62}")
