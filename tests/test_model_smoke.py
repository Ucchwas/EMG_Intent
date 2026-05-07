from __future__ import annotations

import unittest
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data.dataset import DomainBalancedSampler, get_dataloader
from data.intent_primitives import (
    NUM_PRIMITIVE_TARGETS,
    decode_factors_from_primitives,
    primitive_targets_from_finger_trajectory,
)
from data.intent_hierarchy import (
    DIRECTION_EXTEND,
    DIRECTION_FLEX,
    NUM_HIER_INTENT_TARGETS,
    decode_hierarchical_factors,
    direction_from_hier_state,
    hier_state_from_finger_trajectory,
)
from data.program_intent import (
    HAND_CONTEXTS,
    MOTION_STYLES,
    OBJECT_CONTEXTS,
    PROGRAM_ACTION_FEATURE_DIM,
    PROGRAM_ACTION_TOKEN_COUNT,
    PROGRAM_FAMILIES,
    PROGRAM_POSE_FEATURE_DIM,
    PROGRAM_TAGS,
    PROGRAM_PRIMITIVES,
    STAGE_NAMES,
    STAGE_TO_FAMILY,
    STAGE_TO_HAND_CONTEXT,
    STAGE_TO_MOTION_STYLE,
    STAGE_TO_OBJECT_CONTEXT,
    STAGE_TO_TAGS,
    validate_stage_mapping,
)
from data.vocab import FACTOR2IDX
from models.hierarchical_intent_model import HierarchicalIntentModel
from models.intent_model import EMGIntentModel
from models.primitive_intent_model import PrimitiveEMGIntentModel
from models.program_intent_model import ProgramIntentModel
from models.sequence_intent_model import SequenceEMGIntentModel
from scripts.evaluate_calibrated import _support_query_indices
from train.program_calibration import calibrated_stage_metrics
from train.program_trainer import (
    ProgramTrainer,
    _fewshot_feature_views,
    _support_query_by_stage,
    _support_query_by_stage_sessions_per_class,
)
from train.trainer import Trainer


class ModelSmokeTests(unittest.TestCase):
    def _cfg(self):
        with open("configs/synthetic_cpu.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["data"]["synthetic_session_seconds"] = 4.0
        cfg["data"]["n_synthetic_sessions"] = 2
        cfg["data"]["n_synthetic_val_sessions"] = 1
        cfg["training"]["epochs"] = 1
        cfg["training"]["batch_size"] = 2
        cfg["training"]["num_workers"] = 0
        cfg["training"]["class_balance_max_samples"] = 16
        return cfg

    def _program_cfg(self):
        cfg = self._cfg()
        cfg["phase"] = "program_intent_v5"
        cfg["data"]["task"] = "program_intent_v5"
        cfg["data"]["sequence_training"] = False
        cfg["data"]["program_clip_sec"] = 2.0
        cfg["data"]["program_clip_stride_sec"] = 1.0
        cfg["data"]["program_aux_pose_factors"] = True
        cfg["data"]["program_pose_feature_dim"] = PROGRAM_POSE_FEATURE_DIM
        cfg["data"]["program_action_tokens"] = True
        cfg["data"]["program_action_token_count"] = PROGRAM_ACTION_TOKEN_COUNT
        cfg["data"]["program_action_feature_dim"] = PROGRAM_ACTION_FEATURE_DIM
        cfg["data"]["program_action_window_sec"] = 1.0
        cfg["data"]["program_action_tokenizer_max_sessions"] = 4
        cfg["data"]["program_action_tokenizer_max_clips_per_session"] = 2
        cfg["model"]["type"] = "program_intent_v5"
        cfg["model"]["program_head"] = {
            "classifier_hidden": 128,
            "metric_dim": 32,
            "use_pose_teacher": True,
            "decoder_layers": 1,
            "decoder_heads": 4,
            "decoder_ffn_dim": 384,
            "pool_hidden": 96,
            "temporal_kernels": [5, 9],
            "dropout": 0.1,
            "samples_per_token": 40,
        }
        cfg["model"]["program_teacher"] = {
            "hidden_dim": 128,
            "pool_hidden": 96,
        }
        return cfg

    def test_forward_shapes_include_finger_trajectory(self):
        cfg = self._cfg()
        model = SequenceEMGIntentModel(cfg)
        emg_len = int(model.clip_emg_len)
        nwin = int(model.num_subwindows)
        out = model(torch.randn(2, cfg["data"]["num_channels"], emg_len))
        self.assertEqual(tuple(out["intent_state"].shape), (2, nwin, 13))
        self.assertEqual(tuple(out["pose"].shape), (2, nwin, 20, 30))
        self.assertEqual(tuple(out["finger"].shape), (2, nwin, 5, 30))
        self.assertEqual(tuple(out["emg_tokens"].shape[:2]), (2, nwin))
        self.assertIn("domain_logits", out)
        for key, logits in out["logits"].items():
            self.assertEqual(tuple(logits.shape[:2]), (2, nwin))

    def test_primitive_forward_shapes(self):
        cfg = self._cfg()
        cfg["model"]["type"] = "primitive"
        model = PrimitiveEMGIntentModel(cfg)
        emg_len = int(model.clip_emg_len)
        nwin = int(model.num_subwindows)
        out = model(torch.randn(2, cfg["data"]["num_channels"], emg_len))
        self.assertEqual(tuple(out["primitive_state"].shape), (2, nwin, NUM_PRIMITIVE_TARGETS))
        self.assertEqual(tuple(out["primitive_logvar"].shape), (2, nwin, NUM_PRIMITIVE_TARGETS))
        self.assertEqual(tuple(out["intent_state"].shape), (2, nwin, 13))
        self.assertEqual(tuple(out["pose"].shape), (2, nwin, 20, 30))
        self.assertEqual(tuple(out["finger"].shape), (2, nwin, 5, 30))
        for key, logits in out["logits"].items():
            self.assertEqual(tuple(logits.shape[:2]), (2, nwin))

    def test_hierarchical_forward_shapes(self):
        cfg = self._cfg()
        cfg["model"]["type"] = "hierarchical"
        model = HierarchicalIntentModel(cfg)
        emg_len = int(model.clip_emg_len)
        nwin = int(model.num_subwindows)
        out = model(torch.randn(2, cfg["data"]["num_channels"], emg_len))
        self.assertEqual(tuple(out["intent_state_v3"].shape), (2, nwin, NUM_HIER_INTENT_TARGETS))
        self.assertEqual(tuple(out["intent_state"].shape), (2, nwin, 13))
        self.assertEqual(tuple(out["direction_logits"].shape), (2, nwin, 2))
        self.assertEqual(tuple(out["pose"].shape), (2, nwin, 20, 30))
        self.assertEqual(tuple(out["finger"].shape), (2, nwin, 5, 30))
        for key, logits in out["logits"].items():
            self.assertEqual(tuple(logits.shape[:2]), (2, nwin))
        for key, emb in out["factor_embeddings"].items():
            self.assertEqual(tuple(emb.shape[:2]), (2, nwin))

    def test_program_stage_mapping_is_complete(self):
        validate_stage_mapping(STAGE_NAMES)
        self.assertEqual(len(STAGE_NAMES), 29)
        for stage in STAGE_NAMES:
            self.assertIn(STAGE_TO_FAMILY[stage], PROGRAM_FAMILIES)
            self.assertIn(STAGE_TO_HAND_CONTEXT[stage], HAND_CONTEXTS)
            self.assertIn(STAGE_TO_MOTION_STYLE[stage], MOTION_STYLES)
            self.assertIn(STAGE_TO_OBJECT_CONTEXT[stage], OBJECT_CONTEXTS)
            self.assertGreater(len(STAGE_TO_TAGS[stage]), 0)
            for tag in STAGE_TO_TAGS[stage]:
                self.assertIn(tag, PROGRAM_PRIMITIVES)

    def test_program_dataset_batch_and_forward_shapes(self):
        cfg = self._program_cfg()
        loader, _ = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["emg_clip"].shape), (2, cfg["data"]["num_channels"], 4000))
        self.assertEqual(tuple(batch["program_tag_multi"].shape), (2, len(PROGRAM_TAGS)))
        self.assertEqual(tuple(batch["program_primitive_multi"].shape), (2, len(PROGRAM_PRIMITIVES)))
        self.assertEqual(tuple(batch["hand_context_label"].shape), (2,))
        self.assertEqual(tuple(batch["motion_style_label"].shape), (2,))
        self.assertEqual(tuple(batch["object_context_label"].shape), (2,))
        self.assertIn("moving_hand_label", batch)
        self.assertIn("program_stage_seen", batch)
        self.assertEqual(tuple(batch["program_aux_handshape_label"].shape), (2,))
        self.assertEqual(tuple(batch["program_pose_features"].shape), (2, PROGRAM_POSE_FEATURE_DIM))
        self.assertEqual(tuple(batch["program_action_features"].shape), (2, 2, PROGRAM_ACTION_FEATURE_DIM))
        self.assertEqual(tuple(batch["program_action_token_label"].shape), (2, 2))
        self.assertEqual(tuple(batch["program_action_token_soft"].shape), (2, 2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertTrue(torch.allclose(batch["program_action_token_soft"].sum(dim=-1), torch.ones(2, 2), atol=1e-5))
        self.assertTrue(torch.equal(batch["program_action_token_soft"].argmax(dim=-1), batch["program_action_token_label"]))
        model = ProgramIntentModel(cfg)
        out = model(
            batch["emg_clip"],
            pose_features=batch["program_pose_features"],
            pose_action_features=batch["program_action_features"],
        )
        self.assertEqual(tuple(out["family_logits"].shape), (2, len(PROGRAM_FAMILIES)))
        self.assertEqual(tuple(out["tag_logits"].shape), (2, len(PROGRAM_TAGS)))
        self.assertEqual(tuple(out["primitive_logits"].shape), (2, len(PROGRAM_PRIMITIVES)))
        self.assertEqual(tuple(out["hand_context_logits"].shape), (2, len(HAND_CONTEXTS)))
        self.assertEqual(tuple(out["motion_style_logits"].shape), (2, len(MOTION_STYLES)))
        self.assertEqual(tuple(out["object_context_logits"].shape), (2, len(OBJECT_CONTEXTS)))
        self.assertEqual(tuple(out["stage_logits"].shape), (2, len(STAGE_NAMES)))
        self.assertEqual(tuple(out["action_token_logits"].shape), (2, 2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertEqual(tuple(out["action_hist"].shape), (2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertTrue(torch.allclose(out["action_hist"].sum(dim=-1), torch.ones(2), atol=1e-5))
        self.assertEqual(tuple(out["moving_hand_logits"].shape), (2, 3))
        self.assertEqual(tuple(out["diagnostic_logits"]["HANDSHAPE"].shape), (2, 3))
        self.assertIn("stage", out["embeddings"])
        self.assertEqual(tuple(out["stage_semantic_prototypes"].shape), (len(STAGE_NAMES), 32))
        self.assertIn("teacher", out)
        self.assertEqual(tuple(out["teacher"]["stage_logits"].shape), (2, len(STAGE_NAMES)))
        self.assertEqual(tuple(out["teacher"]["action_token_logits"].shape), (2, 1, 2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertEqual(tuple(out["teacher"]["action_hist"].shape), (2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertEqual(tuple(out["teacher"]["embeddings"]["stage"].shape), (2, 32))
        self.assertEqual(tuple(out["teacher"]["stage_semantic_prototypes"].shape), (len(STAGE_NAMES), 32))

    def test_program_session_bag_batch_and_forward_shapes(self):
        cfg = self._program_cfg()
        cfg["data"]["program_session_bag"] = True
        cfg["data"]["program_bag_clips_train"] = 3
        cfg["data"]["program_bag_clips_eval"] = 4
        loader, _ = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["emg_bag"].shape), (2, 3, cfg["data"]["num_channels"], 4000))
        self.assertEqual(tuple(batch["program_tag_multi"].shape), (2, len(PROGRAM_TAGS)))
        self.assertEqual(tuple(batch["hand_context_label"].shape), (2,))
        self.assertEqual(tuple(batch["program_aux_activity_label"].shape), (2, 3))
        self.assertEqual(tuple(batch["program_pose_features"].shape), (2, 3, PROGRAM_POSE_FEATURE_DIM))
        self.assertEqual(tuple(batch["program_action_features"].shape), (2, 3, 2, PROGRAM_ACTION_FEATURE_DIM))
        self.assertEqual(tuple(batch["program_action_token_label"].shape), (2, 3, 2))
        self.assertEqual(tuple(batch["program_action_token_soft"].shape), (2, 3, 2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertTrue(torch.allclose(batch["program_action_token_soft"].sum(dim=-1), torch.ones(2, 3, 2), atol=1e-5))
        model = ProgramIntentModel(cfg)
        out = model(
            batch["emg_bag"],
            pose_features=batch["program_pose_features"],
            pose_action_features=batch["program_action_features"],
        )
        self.assertEqual(tuple(out["family_logits"].shape), (2, len(PROGRAM_FAMILIES)))
        self.assertEqual(tuple(out["tag_logits"].shape), (2, len(PROGRAM_TAGS)))
        self.assertEqual(tuple(out["hand_context_logits"].shape), (2, len(HAND_CONTEXTS)))
        self.assertEqual(tuple(out["motion_style_logits"].shape), (2, len(MOTION_STYLES)))
        self.assertEqual(tuple(out["object_context_logits"].shape), (2, len(OBJECT_CONTEXTS)))
        self.assertEqual(tuple(out["stage_logits"].shape), (2, len(STAGE_NAMES)))
        self.assertIn("clip_logits", out)
        self.assertEqual(tuple(out["clip_logits"]["stage_logits"].shape), (2, 3, len(STAGE_NAMES)))
        self.assertEqual(tuple(out["clip_logits"]["hand_context_logits"].shape), (2, 3, len(HAND_CONTEXTS)))
        self.assertEqual(tuple(out["clip_diagnostic_logits"]["ACTIVITY"].shape), (2, 3, 2))
        self.assertEqual(tuple(out["clip_embeddings"]["stage"].shape), (2, 3, 32))
        self.assertEqual(tuple(out["action_token_logits"].shape), (2, 3, 2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertEqual(tuple(out["action_hist"].shape), (2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertTrue(torch.allclose(out["action_hist"].sum(dim=-1), torch.ones(2), atol=1e-5))
        self.assertEqual(tuple(out["bag_weights"].shape), (2, 3))
        self.assertIn("teacher", out)
        self.assertEqual(tuple(out["teacher"]["stage_logits"].shape), (2, len(STAGE_NAMES)))
        self.assertEqual(tuple(out["teacher"]["action_token_logits"].shape), (2, 3, 2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertEqual(tuple(out["teacher"]["action_hist"].shape), (2, PROGRAM_ACTION_TOKEN_COUNT))
        self.assertEqual(tuple(out["teacher"]["clip_logits"]["stage_logits"].shape), (2, 3, len(STAGE_NAMES)))
        self.assertEqual(tuple(out["teacher"]["clip_embeddings"]["stage"].shape), (2, 3, 32))

    def test_program_loss_is_finite(self):
        cfg = self._program_cfg()
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        batch = next(iter(loader))
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        trainer._fit_weights()
        out = model(
            batch["emg_clip"],
            pose_features=batch["program_pose_features"],
            pose_action_features=batch["program_action_features"],
        )
        loss, parts = trainer._compute_loss(out, batch)
        self.assertTrue(torch.isfinite(loss))
        for key in (
            "teacher", "distill_logit", "distill_embedding", "distill_contrastive",
            "action_token", "action_hist", "action_hist_contrastive",
        ):
            self.assertIn(key, parts)
        for value in parts.values():
            self.assertTrue(torch.isfinite(torch.tensor(value)))

    def test_program_teacher_distillation_touches_student_parameters(self):
        cfg = self._program_cfg()
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        batch = next(iter(loader))
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        trainer._fit_weights()
        out = model(
            batch["emg_clip"],
            pose_features=batch["program_pose_features"],
            pose_action_features=batch["program_action_features"],
        )
        loss, _ = trainer._compute_loss(out, batch, epoch=trainer.teacher_warmup_epochs + 1)
        loss.backward()
        student_grads = [
            p.grad for name, p in model.named_parameters()
            if name.startswith(("encoder", "shared", "stage_head", "embedding_heads")) and p.requires_grad
        ]
        self.assertTrue(student_grads)
        self.assertTrue(any(g is not None and float(g.abs().sum()) > 0.0 for g in student_grads))

    def test_program_teacher_embedding_geometry_receives_gradients(self):
        cfg = self._program_cfg()
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        batch = next(iter(loader))
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        trainer._fit_weights()
        out = model(
            batch["emg_clip"],
            pose_features=batch["program_pose_features"],
            pose_action_features=batch["program_action_features"],
        )
        loss, parts = trainer._compute_loss(out, batch, epoch=trainer.teacher_warmup_epochs + 1)
        self.assertIn("teacher_metric", parts)
        loss.backward()
        missing = [
            name for name, param in model.named_parameters()
            if name.startswith(("pose_teacher.embedding_heads", "pose_teacher.stage_semantic_proj"))
            and param.requires_grad
            and (param.grad is None or float(param.grad.abs().sum()) == 0.0)
        ]
        self.assertEqual(missing, [])

    def test_program_frozen_teacher_is_no_grad_distillation_target(self):
        cfg = self._program_cfg()
        cfg["training"]["program_teacher_loss_weight"] = 0.0
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        batch = next(iter(loader))
        model = ProgramIntentModel(cfg)
        model.set_pose_teacher_frozen(True)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        trainer._fit_weights()
        opt_param_ids = {
            id(p)
            for group in trainer.optimizer.param_groups
            for p in group["params"]
        }
        teacher_param_ids = {id(p) for p in model.pose_teacher.parameters()}
        self.assertTrue(teacher_param_ids)
        self.assertTrue(opt_param_ids.isdisjoint(teacher_param_ids))
        out = model(
            batch["emg_clip"],
            pose_features=batch["program_pose_features"],
            pose_action_features=batch["program_action_features"],
        )
        self.assertIn("teacher", out)
        self.assertFalse(out["teacher"]["stage_logits"].requires_grad)
        loss, parts = trainer._compute_loss(out, batch, epoch=trainer.teacher_warmup_epochs + 1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        teacher_grads = [
            p.grad for name, p in model.named_parameters()
            if name.startswith("pose_teacher")
        ]
        self.assertTrue(teacher_grads)
        self.assertTrue(all(g is not None and float(g.abs().sum()) == 0.0 for g in teacher_grads))
        student_grads = [
            p.grad for name, p in model.named_parameters()
            if name.startswith(("encoder", "shared", "stage_head", "embedding_heads")) and p.requires_grad
        ]
        self.assertTrue(any(g is not None and float(g.abs().sum()) > 0.0 for g in student_grads))

    def test_program_official_fewshot_view_excludes_semantic_logits(self):
        rng = np.random.default_rng(5)
        stage_emb = rng.normal(size=(6, 4)).astype(np.float32)
        hist = np.abs(rng.normal(size=(6, 3))).astype(np.float32)
        semantic = rng.normal(size=(6, 5)).astype(np.float32)
        views = _fewshot_feature_views(stage_emb, hist, hist_weight=1.25, semantic_feat=semantic, semantic_weight=0.0)
        official, blocks = views["embedding_token_hist"]
        semantic_fused, sem_blocks = views["embedding_token_hist_semantic"]
        self.assertEqual(official.shape, (6, 7))
        self.assertEqual(blocks, [4, 3])
        self.assertEqual(semantic_fused.shape, (6, 12))
        self.assertEqual(sem_blocks, [4, 3, 5])
        rich_views = _fewshot_feature_views(
            stage_emb,
            hist,
            hist_weight=1.25,
            semantic_feat=semantic,
            semantic_weight=0.0,
            clip_stage_emb_mean=rng.normal(size=(6, 4)).astype(np.float32),
            clip_stage_emb_std=np.abs(rng.normal(size=(6, 4))).astype(np.float32),
            clip_stage_emb_attn=rng.normal(size=(6, 4)).astype(np.float32),
        )
        self.assertIn("rich_embedding_token_hist", rich_views)
        rich, rich_blocks = rich_views["rich_embedding_token_hist"]
        self.assertEqual(rich.shape, (6, 19))
        self.assertEqual(rich_blocks, [4, 4, 4, 4, 3])

    def test_program_relational_teacher_loss_is_finite(self):
        cfg = self._program_cfg()
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        stage_raw = torch.randn(4, 32, requires_grad=True)
        stage = F.normalize(stage_raw, dim=-1)
        teacher_stage = F.normalize(torch.randn(4, 32), dim=-1)
        hist_raw = torch.randn(4, PROGRAM_ACTION_TOKEN_COUNT, requires_grad=True)
        hist = torch.softmax(hist_raw, dim=-1)
        teacher_hist = torch.softmax(torch.randn(4, PROGRAM_ACTION_TOKEN_COUNT), dim=-1)
        out = {
            "stage_logits": torch.randn(4, len(STAGE_NAMES), requires_grad=True),
            "embeddings": {"stage": stage},
            "action_hist": hist,
            "teacher": {
                "stage_logits": torch.randn(4, len(STAGE_NAMES)),
                "embeddings": {"stage": teacher_stage},
                "action_hist": teacher_hist,
            },
        }
        loss = trainer._teacher_relational_loss(out)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(stage_raw.grad)
        self.assertGreater(float(stage_raw.grad.abs().sum()), 0.0)

    def test_program_support_conditioned_episode_loss_uses_memory(self):
        cfg = self._program_cfg()
        cfg["training"]["program_episodic_min_support"] = 4
        cfg["training"]["program_episodic_support_per_class"] = 2
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        dim = 32 + PROGRAM_ACTION_TOKEN_COUNT
        bank = trainer._metric_bank("stage_hist", dim, torch.device("cpu"), torch.float32)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
        centers = F.normalize(torch.randn(4, dim), dim=-1)
        bank["emb"][:8] = F.normalize(centers[labels] + 0.02 * torch.randn(8, dim), dim=-1)
        bank["labels"][:8] = labels
        bank["filled"] = 8
        query_labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        stage_raw = torch.randn(4, 32, requires_grad=True)
        stage_emb = F.normalize(stage_raw, dim=-1)
        hist_raw = torch.randn(4, PROGRAM_ACTION_TOKEN_COUNT, requires_grad=True)
        hist = torch.softmax(hist_raw, dim=-1)
        out = {
            "stage_logits": torch.randn(4, len(STAGE_NAMES), requires_grad=True),
            "embeddings": {"stage": stage_emb},
            "action_hist": hist,
        }
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            loss = trainer._support_conditioned_episode_loss(out, query_labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(stage_raw.grad)

    def test_program_metric_loss_is_nonzero_with_support_memory(self):
        cfg = self._program_cfg()
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        emb = torch.randn(8, 32)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
        loss = trainer._prototype_loss(emb, labels, num_classes=4, memory_key="unit")
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach()), 0.0)

    def test_program_v4_adapter_loss_uses_metric_memory(self):
        cfg = self._program_cfg()
        loader, sampler = get_dataloader(cfg["data"], split="train", batch_size=2, num_workers=0)
        model = ProgramIntentModel(cfg)
        trainer = ProgramTrainer(model, loader, {}, cfg, device="cpu", rank=0, world_size=1, train_sampler=sampler)
        batch = next(iter(loader))
        out = model(batch["emg_clip"])
        bank = trainer._metric_bank("stage", out["embeddings"]["stage"].shape[-1], torch.device("cpu"), out["embeddings"]["stage"].dtype)
        labels = batch["program_stage_label"].to(torch.long)
        extra = torch.tensor([(int(labels[0]) + 1) % len(STAGE_NAMES)], dtype=torch.long)
        support_labels = torch.cat([labels.repeat(3), extra.repeat(2)], dim=0)[:8]
        n = int(support_labels.numel())
        bank["emb"][:n] = F.normalize(torch.randn(n, out["embeddings"]["stage"].shape[-1]), dim=-1)
        bank["labels"][:n] = support_labels
        bank["filled"] = n
        loss = trainer._adapter_stage_loss(out, batch["program_stage_label"])
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.detach()), 0.0)

    def test_program_v4_adapter_improves_shifted_synthetic_stage_task(self):
        rng = np.random.default_rng(3)
        num_classes = 4
        dim = 16
        base = rng.normal(size=(num_classes, dim)).astype(np.float32)
        base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-8)
        emb = []
        labels = []
        sessions = []
        for cls in range(num_classes):
            for sess in range(4):
                shift = rng.normal(scale=0.18, size=(dim,)).astype(np.float32)
                for _ in range(3):
                    emb.append(base[cls] + shift + rng.normal(scale=0.05, size=(dim,)).astype(np.float32))
                    labels.append(cls)
                    sessions.append(f"c{cls}_s{sess}")
        emb = np.asarray(emb, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        support, query = _support_query_by_stage_sessions_per_class(
            labels,
            np.asarray(sessions),
            support_sessions_per_class=1,
            seed=0,
        )
        bad_logits = rng.normal(scale=0.01, size=(labels.shape[0], len(STAGE_NAMES))).astype(np.float32)
        result = calibrated_stage_metrics(
            emb,
            labels,
            support,
            query,
            stage_logits=bad_logits,
            semantic_prototypes=None,
            num_classes=len(STAGE_NAMES),
        )
        self.assertGreater(result["adapter_inductive_stage_macro_f1"], 0.80)
        self.assertGreater(result["adapter_inductive_stage_macro_f1"], result["raw_logit_stage_macro_f1"])
        self.assertIn("logistic_stage_macro_f1", result)
        self.assertIn("ridge_proto_ensemble_stage_macro_f1", result)
        self.assertEqual(result["official_mode"], "ridge")
        self.assertAlmostEqual(result["stage_macro_f1"], result["ridge_stage_macro_f1"])

    def test_program_fewshot_support_budget_is_total_and_session_disjoint(self):
        stage = np.repeat(np.arange(3), 10)
        session = np.asarray(
            [f"c{cls}_s{sess}" for cls in range(3) for sess in (0, 1) for _ in range(5)]
        )
        support, query = _support_query_by_stage(stage, session, support_size=4, seed=0)
        self.assertLessEqual(support.size, 4)
        self.assertGreater(support.size, 0)
        self.assertGreater(query.size, 0)
        self.assertTrue(set(session[support]).isdisjoint(set(session[query])))

    def test_program_fewshot_support_sessions_per_class_is_disjoint(self):
        stage = np.repeat(np.arange(2), 12)
        session = np.asarray(
            [f"c{cls}_s{sess}" for cls in range(2) for sess in (0, 1, 2) for _ in range(4)]
        )
        support, query = _support_query_by_stage_sessions_per_class(stage, session, support_sessions_per_class=1, seed=0)
        self.assertGreater(support.size, 0)
        self.assertGreater(query.size, 0)
        self.assertTrue(set(session[support]).isdisjoint(set(session[query])))
        for cls in np.unique(stage):
            self.assertGreater(int((stage[support] == cls).sum()), 0)

    def test_calibrated_context_context_lengths_have_expected_subwindows(self):
        cfg = self._cfg()
        cfg["model"]["type"] = "calibrated_context"
        for clip_sec in (1.0, 2.0, 4.0, 6.0, 8.0):
            cfg["data"]["clip_sec"] = clip_sec
            model = HierarchicalIntentModel(cfg)
            expected = int(round((clip_sec - cfg["data"]["window_sec"]) / cfg["data"]["subwindow_stride_sec"])) + 1
            self.assertEqual(model.num_subwindows, expected)
            out = model(torch.randn(1, cfg["data"]["num_channels"], int(model.clip_emg_len)))
            self.assertEqual(tuple(out["intent_state_v3"].shape[:2]), (1, expected))
            self.assertIn("context_state_tokens", out)

    def test_support_query_prefers_session_disjoint_split(self):
        domain = torch.tensor([1] * 12).numpy()
        session = torch.tensor([10] * 4 + [11] * 4 + [12] * 4).numpy()
        support, query = _support_query_indices(domain, session, support_size=4, seed=0)
        self.assertGreater(support.size, 0)
        self.assertGreater(query.size, 0)
        self.assertTrue(set(session[support]).isdisjoint(set(session[query])))

    def test_primitive_targets_decode_motion_activity(self):
        finger = torch.zeros(30, 5).numpy().astype("float32")
        finger[:6, :] = 0.20
        finger[-6:, :] = 0.75
        prim = primitive_targets_from_finger_trajectory(finger)
        self.assertEqual(prim.shape[0], NUM_PRIMITIVE_TARGETS)
        decoded = decode_factors_from_primitives(prim[None, :])
        self.assertEqual(decoded["MOTION"][0], 1)  # flex
        self.assertEqual(decoded["ACTIVITY"][0], 1)  # moving

    def test_hierarchical_posture_uses_full_window_median(self):
        finger = torch.zeros(30, 5).numpy().astype("float32")
        finger[:6, :] = 0.10
        finger[6:24, :] = 0.30
        finger[-6:, :] = 0.80
        state = hier_state_from_finger_trajectory(finger)
        decoded = decode_hierarchical_factors(state)
        self.assertEqual(decoded["HANDSHAPE"][0], FACTOR2IDX["HANDSHAPE"]["open"])

    def test_hierarchical_motion_hold_is_activity_composed(self):
        finger = torch.zeros(30, 5).numpy().astype("float32")
        finger[:, :] = 0.45
        finger[-6:, :] = 0.50
        state = hier_state_from_finger_trajectory(finger)
        decoded = decode_hierarchical_factors(state)
        direction, mask = direction_from_hier_state(state)
        self.assertEqual(decoded["ACTIVITY"][0], FACTOR2IDX["ACTIVITY"]["stable"])
        self.assertEqual(decoded["MOTION"][0], FACTOR2IDX["MOTION"]["hold"])
        self.assertFalse(bool(mask[0]))
        self.assertIn(int(direction[0]), (DIRECTION_EXTEND, DIRECTION_FLEX))

    def test_class_weight_fit_populates_all_factors(self):
        cfg = self._cfg()
        train_loader, sampler = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        model = SequenceEMGIntentModel(cfg)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loaders={},
            cfg=cfg,
            device="cpu",
            rank=0,
            world_size=1,
            train_sampler=sampler,
        )
        trainer._fit_class_weights()
        for key, weights in trainer.class_weights.items():
            self.assertEqual(weights.numel(), len(trainer.class_weights[key]))
            self.assertTrue(torch.isfinite(weights).all())

    def test_dataset_batch_contains_robust_and_legacy_targets(self):
        cfg = self._cfg()
        train_loader, _ = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        batch = next(iter(train_loader))
        self.assertIn("emg_clip", batch)
        self.assertIn("window_mask", batch)
        nwin = int((cfg["data"]["clip_sec"] - cfg["data"]["window_sec"]) / cfg["data"]["subwindow_stride_sec"]) + 1
        self.assertEqual(tuple(batch["intent_state_targets"].shape), (2, nwin, 13))
        self.assertIn("intent_state_v3", batch)
        self.assertEqual(tuple(batch["intent_state_v3"].shape), (2, nwin, NUM_HIER_INTENT_TARGETS))
        self.assertIn("direction_label", batch)
        self.assertIn("direction_mask", batch)
        self.assertIn("primitive_targets", batch)
        self.assertEqual(tuple(batch["primitive_targets"].shape), (2, nwin, NUM_PRIMITIVE_TARGETS))
        self.assertIn("activity_label", batch)
        self.assertIn("activity_soft", batch)
        self.assertIn("legacy_speed_label", batch)
        self.assertIn("scalar_targets", batch)
        self.assertEqual(tuple(batch["scalar_targets"].shape), (2, nwin, 18))

    def test_domain_balanced_sampler_is_selected(self):
        cfg = self._cfg()
        cfg["data"]["sampler_mode"] = "domain_balanced"
        cfg["data"]["sampler_balance_groups"] = ["session"]
        train_loader, sampler = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        self.assertIsInstance(sampler, DomainBalancedSampler)
        self.assertIs(train_loader.sampler_ref, sampler)
        self.assertEqual(len(sampler), len(train_loader.dataset))

    def test_cls_loss_reports_hard_and_soft_terms(self):
        cfg = self._cfg()
        train_loader, sampler = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        batch = next(iter(train_loader))
        model = SequenceEMGIntentModel(cfg)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loaders={},
            cfg=cfg,
            device="cpu",
            rank=0,
            world_size=1,
            train_sampler=sampler,
        )
        trainer._fit_class_weights()
        out = model(
            batch["emg_clip"],
            pose_targets=batch["pose_target_normed"],
            finger_targets=batch["finger_target_normed"],
        )
        losses = trainer._cls_loss(out["logits"], batch)
        for key in ("total", "hard_total", "soft_total"):
            self.assertIn(key, losses)
            self.assertTrue(torch.isfinite(losses[key]))
            self.assertGreaterEqual(float(losses[key].detach()), 0.0)

    def test_domain_warmup_keeps_condition_path_trainable(self):
        cfg = self._cfg()
        train_loader, sampler = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        batch = next(iter(train_loader))
        model = SequenceEMGIntentModel(cfg)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loaders={},
            cfg=cfg,
            device="cpu",
            rank=0,
            world_size=1,
            train_sampler=sampler,
        )
        outputs = model(
            batch["emg_clip"],
            pose_targets=batch["pose_target_normed"],
            finger_targets=batch["finger_target_normed"],
            domain_grl_weight=0.0,
        )
        loss = trainer._domain_loss(outputs, batch)
        loss.backward()
        grads = [
            p.grad for name, p in model.named_parameters()
            if name.startswith("domain_condition")
        ]
        self.assertTrue(grads)
        self.assertTrue(all(g is not None for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads if g is not None))

    def test_full_sequence_training_loss_touches_all_parameters(self):
        cfg = self._cfg()
        train_loader, sampler = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        batch = next(iter(train_loader))
        model = SequenceEMGIntentModel(cfg)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loaders={},
            cfg=cfg,
            device="cpu",
            rank=0,
            world_size=1,
            train_sampler=sampler,
        )
        trainer._fit_class_weights()
        outputs = trainer._forward_model(batch, domain_grl_weight=0.0)
        cls = trainer._cls_loss(outputs["logits"], batch)
        state_tgt = batch["intent_state_targets"].to(outputs["intent_state"].dtype)
        pose_tgt = batch["pose_target_normed"].to(outputs["pose"].dtype)
        finger_tgt = batch["finger_target_normed"].to(outputs["finger"].dtype)
        loss = (
            cls["total"]
            + trainer._reg_loss(outputs["intent_state"], state_tgt)
            + trainer._pose_loss(outputs["pose"], pose_tgt)
            + trainer._velocity_loss(outputs["pose"], pose_tgt)
            + trainer._finger_loss(outputs["finger"], finger_tgt)
            + trainer._finger_velocity_loss(outputs["finger"], finger_tgt)
            + trainer._threshold_margin_loss(outputs["intent_state"].float(), batch)
            + trainer._contrastive_loss(outputs, batch)
            + trainer._supervised_contrastive_loss(outputs, batch)
            + trainer._domain_loss(outputs, batch)
            + trainer._temporal_consistency_loss(outputs, batch)
            + trainer._group_dro_loss(outputs["logits"], batch)
        )
        loss.backward()
        missing = [
            name for name, param in model.named_parameters()
            if param.requires_grad and param.grad is None
        ]
        self.assertEqual(missing, [])

    def test_classification_finetune_reweights_losses(self):
        cfg = self._cfg()
        cfg["training"]["classification_finetune_start_epoch"] = 2
        cfg["training"]["finetune_cls_multiplier"] = 1.5
        cfg["training"]["finetune_aux_multiplier"] = 0.2
        cfg["training"]["finetune_reg_multiplier"] = 0.25
        model = SequenceEMGIntentModel(cfg)
        train_loader, sampler = get_dataloader(
            cfg["data"], split="train", batch_size=2, num_workers=0
        )
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loaders={},
            cfg=cfg,
            device="cpu",
            rank=0,
            world_size=1,
            train_sampler=sampler,
        )
        warmup = trainer._active_loss_weights(1)
        finetune = trainer._active_loss_weights(
            int(cfg["training"]["classification_finetune_start_epoch"])
        )
        self.assertEqual(trainer._loss_stage(1), "representation_warmup")
        self.assertEqual(
            trainer._loss_stage(int(cfg["training"]["classification_finetune_start_epoch"])),
            "classification_finetune",
        )
        self.assertGreater(finetune["cls"], warmup["cls"])
        self.assertLess(finetune["pose"], warmup["pose"])
        self.assertLess(finetune["finger"], warmup["finger"])

    def test_checkpoint_records_selected_weight_mode(self):
        cfg = self._cfg()
        with tempfile.TemporaryDirectory() as tmp:
            cfg["training"]["save_dir"] = tmp
            train_loader, sampler = get_dataloader(
                cfg["data"], split="train", batch_size=2, num_workers=0
            )
            model = SequenceEMGIntentModel(cfg)
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loaders={},
                cfg=cfg,
                device="cpu",
                rank=0,
                world_size=1,
                train_sampler=sampler,
            )
            path = trainer.save_checkpoint("mode_test", 1, {"mean_f1": 0.1, "weight_mode": "raw"})
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["selected_weight_mode"], "raw")


if __name__ == "__main__":
    unittest.main()
