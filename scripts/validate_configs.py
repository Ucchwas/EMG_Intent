"""Fail fast on malformed job configs before expensive SLURM steps."""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any, Iterable

import yaml


def _get(cfg: dict, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(dotted)
        cur = cur[part]
    return cur


def _require_float(cfg: dict, dotted: str) -> None:
    try:
        value = _get(cfg, dotted)
    except KeyError:
        return
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{dotted} must be a float, got {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{dotted} must be finite, got {value!r}")


def _require_int(cfg: dict, dotted: str) -> None:
    try:
        value = _get(cfg, dotted)
    except KeyError:
        return
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{dotted} must be an integer, got {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"{dotted} must be non-negative, got {value!r}")


def _validate(path: str, float_keys: Iterable[str], int_keys: Iterable[str]) -> None:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} did not parse to a YAML mapping")
    for key in float_keys:
        _require_float(cfg, key)
    for key in int_keys:
        _require_int(cfg, key)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate EMG intent YAML configs")
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--ssl-config", default="configs/pretrain_ssl.yaml")
    args = ap.parse_args()

    try:
        _validate(
            args.config,
            float_keys=[
                "training.learning_rate",
                "training.weight_decay",
                "training.warmup_ratio",
                "training.program_pose_teacher_learning_rate",
                "training.program_teacher_metric_loss_weight",
                "training.min_teacher_hstage_ridge_f1",
                "training.min_teacher_huser_stage_ridge_f1",
                "training.program_action_token_loss_weight",
                "training.program_action_token_hard_weight",
                "training.program_action_token_soft_weight",
                "training.program_action_token_distill_weight",
                "training.program_action_hist_loss_weight",
                "training.program_action_hist_distill_weight",
                "training.program_action_hist_contrastive_weight",
                "training.program_action_embedding_self_weight",
                "training.program_semantic_fewshot_weight",
                "training.program_action_min_f1",
                "training.program_distill_temperature",
                "training.program_relational_distill_weight",
                "training.program_relational_temperature",
                "training.program_episodic_loss_weight",
                "training.program_episodic_temperature",
                "training.program_episodic_ridge_alpha",
                "training.program_episodic_prototype_weight",
                "training.program_episodic_ridge_weight",
                "data.program_clip_sec",
                "data.program_clip_stride_sec",
                "data.program_action_window_sec",
                "data.program_action_token_soft_temperature",
            ],
            int_keys=[
                "training.epochs",
                "training.batch_size",
                "training.max_train_batches_per_epoch",
                "training.program_pose_teacher_epochs",
                "training.program_teacher_score_support",
                "training.program_episodic_start_epoch",
                "training.program_episodic_support_per_class",
                "training.program_episodic_min_support",
                "data.program_bag_clips_train",
                "data.program_bag_clips_eval",
                "data.program_action_token_count",
                "data.program_action_feature_dim",
                "data.program_action_token_soft_topk",
                "training.program_action_min_f1_epoch",
            ],
        )
        _validate(
            args.ssl_config,
            float_keys=[
                "ssl.learning_rate",
                "ssl.weight_decay",
                "ssl.warmup_ratio",
                "ssl.pose_guided_weight",
                "ssl.pose_contrastive_temperature",
                "ssl.mask_prob",
                "ssl.mask_span_sec",
            ],
            int_keys=[
                "ssl.epochs",
                "ssl.batch_size",
                "ssl.max_train_batches_per_epoch",
                "ssl.num_workers",
            ],
        )
    except Exception as exc:
        print(f"[ERROR] Config validation failed: {exc}", file=sys.stderr)
        return 2

    print(f"[OK] Config validation passed: {os.path.basename(args.config)}, {os.path.basename(args.ssl_config)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
