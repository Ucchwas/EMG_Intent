"""Training entry point for the v7 EMG intent pipeline."""

from __future__ import annotations

import argparse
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
from models.hierarchical_intent_model import HierarchicalIntentModel
from models.intent_model import EMGIntentModel
from models.primitive_intent_model import PrimitiveEMGIntentModel
from models.program_intent_model import ProgramIntentModel
from models.sequence_intent_model import SequenceEMGIntentModel
from train.program_trainer import ProgramTrainer
from train.trainer import Trainer


def data_cfg_with_labeler(cfg: dict) -> dict:
    data_cfg = dict(cfg["data"])
    labeler_cfg = dict(cfg.get("labeler", {}) or {})
    if "thresholds" in labeler_cfg:
        data_cfg["labeler_thresholds"] = dict(labeler_cfg["thresholds"] or {})
    return data_cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_model_summary(model: nn.Module, emg_window: int):
    counts = model.param_count()
    if bool(getattr(model, "is_program_model", False)):
        print("\n  Model summary")
        print("  ─────────────────────────────────────────────────────")
        print(f"  Encoder params         : {counts['encoder']:>12,}")
        print(f"  Program head params    : {counts['program_head']:>12,}")
        print(f"  Total params           : {counts['total']:>12,}")
        print(f"  EMG input              : (batch, {model.num_channels}, {emg_window})")
        print("  Outputs                : action_tokens, family, primitives, hand/motion/object context, moving_hand, stage_id")
        print("  ─────────────────────────────────────────────────────")
        return
    is_sequence = bool(getattr(model, "is_sequence_model", False))
    print("\n  Model summary")
    print("  ─────────────────────────────────────────────────────")
    print(f"  Encoder params         : {counts['encoder']:>12,}")
    if getattr(model, "num_hier_intent_targets", None):
        head_name = "Hierarchical head params"
    elif getattr(model, "num_primitive_targets", None):
        head_name = "Primitive head params"
    else:
        head_name = "Intent head params"
    print(f"  {head_name:<23s}: {counts['intent_head']:>12,}")
    print(f"  Pose decoder params    : {counts['pose_decoder']:>12,}")
    print(f"  Finger head params     : {counts.get('finger_trajectory_head', 0):>12,}")
    if is_sequence:
        print(f"  Pose teacher params    : {counts.get('pose_teacher', 0):>12,}")
        print(f"  Temporal decoder params: {counts.get('temporal_decoder', 0):>12,}")
        print(f"  Domain heads params    : {counts.get('domain_heads', 0):>12,}")
    print(f"  Total params           : {counts['total']:>12,}")
    print(f"  EMG input              : (batch, {model.num_channels}, {emg_window})")
    if is_sequence:
        print(f"  Subwindows             : {model.num_subwindows}")
        if hasattr(model, "num_hier_intent_targets"):
            print(f"  Hier state output      : (batch, {model.num_subwindows}, {model.num_hier_intent_targets})")
        if hasattr(model, "num_primitive_targets"):
            print(f"  Primitive output       : (batch, {model.num_subwindows}, {model.num_primitive_targets})")
        print(f"  Intent-state output    : (batch, {model.num_subwindows}, {model.num_intent_state_targets})")
        print(f"  Pose output            : (batch, {model.num_subwindows}, {model.num_joints}, {model.pose_target_len})")
        print(f"  Finger output          : (batch, {model.num_subwindows}, 5, {model.pose_target_len})")
    else:
        print(f"  Intent-state output    : (batch, {model.num_intent_state_targets})")
        print(f"  Pose output            : (batch, {model.num_joints}, {model.pose_target_len})")
        print(f"  Finger output          : (batch, 5, {model.pose_target_len})")
    print("  ─────────────────────────────────────────────────────")


def verify_forward_pass(model: nn.Module, emg_window: int, device: str):
    from data.vocab import PROGRAM_KEYS, VOCAB
    from data.program_intent import (
        HAND_CONTEXTS,
        MOTION_STYLES,
        MOVING_HANDS,
        OBJECT_CONTEXTS,
        PROGRAM_ACTION_FEATURE_DIM,
        PROGRAM_POSE_FEATURE_DIM,
        PROGRAM_TAGS,
        PROGRAM_ACTION_TOKEN_COUNT,
        PROGRAM_FAMILIES,
        STAGE_NAMES,
    )
    model.eval()
    dummy_emg = torch.randn(2, model.num_channels, emg_window, device=device)
    pose_features = None
    pose_action_features = None
    if bool(getattr(model, "is_program_model", False)) and bool(getattr(model, "use_pose_teacher", False)):
        pose_features = torch.randn(2, PROGRAM_POSE_FEATURE_DIM, device=device)
        pose_action_features = torch.randn(2, model.action_windows, PROGRAM_ACTION_FEATURE_DIM, device=device)
    with torch.no_grad():
        out = model(dummy_emg, pose_features=pose_features, pose_action_features=pose_action_features)
    if bool(getattr(model, "is_program_model", False)):
        print("\n  Forward pass verification:")
        print(f"    tokens             = {tuple(out['tokens'].shape)}")
        print(f"    family_logits      = {tuple(out['family_logits'].shape)}")
        print(f"    tag_logits         = {tuple(out['tag_logits'].shape)}")
        print(f"    hand_context_logits= {tuple(out['hand_context_logits'].shape)}")
        print(f"    motion_style_logits= {tuple(out['motion_style_logits'].shape)}")
        print(f"    object_context_logits= {tuple(out['object_context_logits'].shape)}")
        print(f"    moving_hand_logits = {tuple(out['moving_hand_logits'].shape)}")
        print(f"    stage_logits       = {tuple(out['stage_logits'].shape)}")
        print(f"    action_token_logits= {tuple(out['action_token_logits'].shape)}")
        assert out["family_logits"].shape == (2, len(PROGRAM_FAMILIES))
        assert out["tag_logits"].shape == (2, len(PROGRAM_TAGS))
        assert out["hand_context_logits"].shape == (2, len(HAND_CONTEXTS))
        assert out["motion_style_logits"].shape == (2, len(MOTION_STYLES))
        assert out["object_context_logits"].shape == (2, len(OBJECT_CONTEXTS))
        assert out["moving_hand_logits"].shape == (2, len(MOVING_HANDS))
        assert out["stage_logits"].shape == (2, len(STAGE_NAMES))
        assert out["action_token_logits"].shape == (2, model.action_windows, model.action_token_count)
        for emb in out["embeddings"].values():
            assert emb.shape[0] == 2
        if pose_features is not None:
            assert "teacher" in out
            assert out["teacher"]["stage_logits"].shape == (2, len(STAGE_NAMES))
            assert out["teacher"]["action_token_logits"].shape == (2, 1, model.action_windows, model.action_token_count)
        model.train()
        return
    is_sequence = bool(getattr(model, "is_sequence_model", False))
    nwin = int(getattr(model, "num_subwindows", 1))
    print("\n  Forward pass verification:")
    print(f"    tokens         = {tuple(out['tokens'].shape)}")
    if "intent_state_v3" in out:
        print(f"    intent_state_v3= {tuple(out['intent_state_v3'].shape)}")
    if "primitive_state" in out:
        print(f"    primitive_state= {tuple(out['primitive_state'].shape)}")
    print(f"    intent_state   = {tuple(out['intent_state'].shape)}")
    print(f"    pose           = {tuple(out['pose'].shape)}")
    print(f"    finger         = {tuple(out['finger'].shape)}")
    expected_state = (2, nwin, model.num_intent_state_targets) if is_sequence else (2, model.num_intent_state_targets)
    expected_pose = (2, nwin, model.num_joints, model.pose_target_len) if is_sequence else (2, model.num_joints, model.pose_target_len)
    expected_finger = (2, nwin, 5, model.pose_target_len) if is_sequence else (2, 5, model.pose_target_len)
    assert out["intent_state"].shape == expected_state, (
        f"intent_state shape {out['intent_state'].shape} != {expected_state}"
    )
    assert out["pose"].shape == expected_pose, f"pose shape {out['pose'].shape} != {expected_pose}"
    assert out["finger"].shape == expected_finger, f"finger shape {out['finger'].shape} != {expected_finger}"
    for k in PROGRAM_KEYS:
        expected = (2, nwin, len(VOCAB[k])) if is_sequence else (2, len(VOCAB[k]))
        assert out["logits"][k].shape == expected, (
            f"logits[{k}] shape {out['logits'][k].shape} != {expected}"
        )
        print(f"    logits[{k:<9s}]= {tuple(out['logits'][k].shape)}")
    with torch.no_grad():
        decoded = model.predict_factors(dummy_emg)
        decoded_pose = model.predict_factors_from_pose(dummy_emg)
        decoded_finger = model.predict_factors_from_fingers(dummy_emg)
    for k in PROGRAM_KEYS:
        expected_decode = (2, nwin) if is_sequence else (2,)
        assert decoded[k].shape == expected_decode, f"predict_factors[{k}] shape {decoded[k].shape} != {expected_decode}"
        assert decoded_pose[k].shape == expected_decode, f"predict_factors_from_pose[{k}] shape {decoded_pose[k].shape} != {expected_decode}"
        assert decoded_finger[k].shape == expected_decode, f"predict_factors_from_fingers[{k}] shape {decoded_finger[k].shape} != {expected_decode}"
    print(f"    decoded factors: {sorted(decoded.keys())}")
    model.train()


def main():
    parser = argparse.ArgumentParser(description="Train the EMG intent model (v7 path)")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--resume", default=None, metavar="CHECKPOINT", help="Checkpoint to resume from")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = rank == 0

    # --- GPU validation ---------------------------------------------------
    num_visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if is_main:
        print(f"\n  CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}")
        print(f"  Visible GPUs (torch) : {num_visible_gpus}")
        print(f"  WORLD_SIZE           : {world_size}")

    if num_visible_gpus == 0:
        if world_size > 1:
            if is_main:
                print("\n  [ERROR] No CUDA GPUs visible but WORLD_SIZE > 1. "
                      "Check SLURM --gpus-per-node and CUDA_VISIBLE_DEVICES.")
            sys.exit(1)
        if is_main:
            print("\n  [INFO] No CUDA GPUs visible — falling back to CPU "
                  "(smoke-test mode).")

    if num_visible_gpus > 0 and local_rank >= num_visible_gpus:
        # Torchrun launched more ranks than GPUs exist. Fall back gracefully
        # instead of hitting an opaque CUDA assert.
        print(
            f"  [ERROR][rank{rank}] local_rank={local_rank} but only "
            f"{num_visible_gpus} GPU(s) visible. "
            f"Reduce --nproc_per_node or request more GPUs via SLURM.",
            flush=True,
        )
        sys.exit(1)

    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
        torch.cuda.set_device(local_rank)

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Env-var override: lets job scripts point at an SSL checkpoint without
    # editing the YAML. `training.pretrain_encoder` in the config still wins
    # if explicitly set (so a pinned path isn't clobbered by a stale env).
    env_pretrain = os.environ.get("EMG_PRETRAIN_ENCODER", "").strip()
    if env_pretrain and not cfg.get("training", {}).get("pretrain_encoder"):
        cfg.setdefault("training", {})["pretrain_encoder"] = env_pretrain
        if rank == 0:
            print(f"  Using EMG_PRETRAIN_ENCODER={env_pretrain}")

    data_cfg = data_cfg_with_labeler(cfg)
    train_cfg = cfg["training"]
    eval_cfg = cfg["eval"]
    model_type = str(cfg.get("model", {}).get("type", "")).lower()

    if is_main:
        print(f"\n{'═'*62}")
        if model_type in {"program_intent", "program_intent_v1", "program_intent_v2", "program_intent_v3", "program_intent_v4", "program_intent_v5"}:
            task_name = "Program-intent pose-token distilled action decoding"
        elif model_type in {"calibrated_context", "calibrated_context_v1"}:
            task_name = "Calibrated context-state training"
        else:
            task_name = "Hierarchical metric training" if model_type in {"hierarchical", "hier_intent", "hier_intent_v1"} else "Program learning"
        print(f"  EMG Intent Program Learning — {task_name} (v7 path)")
        print(f"  Config : {args.config}  ({cfg.get('phase', '?')})")
        if world_size > 1:
            print(f"  DDP    : {world_size} GPUs")
        print(f"{'═'*62}")

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed + rank)
    if is_main:
        print(f"\n  Seed: {seed}  (rank-offset applied per GPU)")

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if is_main:
        print(f"  Device: {device}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(local_rank)
            print(f"  GPU   : {torch.cuda.get_device_name(local_rank)}")
            print(f"  VRAM  : {props.total_memory / 1e9:.1f} GB")

    if is_main:
        print("\n  Building model ...")
    sequence_training = bool(data_cfg.get("sequence_training", False)) or float(data_cfg.get("clip_sec", data_cfg.get("window_sec", 1.0))) > float(data_cfg.get("window_sec", 1.0)) + 1e-6
    if model_type in {"program_intent", "program_intent_v1", "program_intent_v2", "program_intent_v3", "program_intent_v4", "program_intent_v5"}:
        model = ProgramIntentModel(cfg).to(device)
    elif model_type in {"hierarchical", "hier_intent", "hier_intent_v1", "calibrated_context", "calibrated_context_v1"}:
        model = HierarchicalIntentModel(cfg).to(device)
    elif model_type == "primitive":
        model = PrimitiveEMGIntentModel(cfg).to(device)
    elif model_type == "sequence" or sequence_training:
        model = SequenceEMGIntentModel(cfg).to(device)
    else:
        model = EMGIntentModel(cfg).to(device)
    is_program_model = bool(getattr(model, "is_program_model", False))

    sample_rate = float(data_cfg.get("sample_rate", 2000))
    window_sec = float(data_cfg.get("window_sec", 1.0))
    context_before = float(data_cfg.get("context_before_sec", 0.0))
    context_after = float(data_cfg.get("context_after_sec", 0.0))
    if is_program_model:
        emg_window = int(getattr(model, "clip_emg_len"))
    elif bool(getattr(model, "is_sequence_model", False)):
        emg_window = int(getattr(model, "clip_emg_len"))
    else:
        emg_window = int(round((window_sec + context_before + context_after) * sample_rate))

    if is_main:
        print_model_summary(model, emg_window)
        verify_forward_pass(model, emg_window, device)

    if world_size > 1:
        find_unused_parameters = bool(train_cfg.get("find_unused_parameters", False))
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=find_unused_parameters)
        if is_main:
            print(f"  DDP find_unused_parameters: {find_unused_parameters}")

    batch_size = int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 0))
    if is_main:
        print(f"\n  Loading datasets (mode={data_cfg.get('mode', 'synthetic')}) ...")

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

    val_loaders = {}
    if is_main:
        t_val = time.time()
        for split_name in eval_cfg["splits"]:
            loader, _ = get_dataloader(
                data_cfg, split=split_name, batch_size=batch_size, num_workers=num_workers,
            )
            val_loaders[split_name] = loader
        print(f"  Validation loaders ready in {time.time() - t_val:.1f}s")

        t_batch = time.time()
        batch = next(iter(train_loader))
        print("\n  Sample training batch:")
        for key in ("emg_bag", "emg_clip", "emg",
                    "program_family_label", "program_tag_multi", "program_primitive_multi", "moving_hand_label",
                    "hand_context_label", "motion_style_label", "object_context_label",
                    "program_stage_label", "program_stage_seen",
                    "program_action_features", "program_action_token_label", "program_action_token_soft",
                    "program_aux_handshape_label", "program_aux_fingers_label",
                    "program_aux_motion_label", "program_aux_activity_label", "program_pose_features",
                    "window_mask", "intent_state_v3", "primitive_targets", "intent_state_targets", "scalar_targets", "pose_target_normed", "finger_target_normed",
                    "direction_label", "direction_mask",
                    "handshape_label", "fingers_label", "motion_label", "activity_label", "speed_label",
                    "handshape_soft", "fingers_soft", "motion_soft", "activity_soft"):
            if key in batch and torch.is_tensor(batch[key]):
                print(f"    {key:<18s}: {tuple(batch[key].shape)}")
        print(f"    first batch time  : {time.time() - t_batch:.1f}s")

    trainer_cls = ProgramTrainer if is_program_model else Trainer
    trainer = trainer_cls(
        model=model,
        train_loader=train_loader,
        val_loaders=val_loaders,
        cfg=cfg,
        device=device,
        rank=rank,
        world_size=world_size,
        train_sampler=train_sampler,
    )

    if args.resume:
        if is_main:
            print(f"\n  Resuming from: {args.resume}")
        trainer.load_checkpoint(args.resume)

    trainer.run()

    if world_size > 1:
        dist.destroy_process_group()

    if is_main:
        save_dir = train_cfg["save_dir"]
        print(f"\n  Checkpoints saved in: {save_dir}/")
        print("  To evaluate the best model:")
        if is_program_model:
            print(f"    python scripts/evaluate_program_intent.py --config {args.config} "
                  f"--checkpoint {save_dir}/best_f1.pt "
                  f"--out {save_dir}/program_eval.json\n")
        else:
            print(f"    python scripts/evaluate.py --config {args.config} "
                  f"--checkpoint {save_dir}/best_f1.pt\n")


if __name__ == "__main__":
    main()
