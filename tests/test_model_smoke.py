from __future__ import annotations

import unittest
import tempfile

import torch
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
from data.vocab import FACTOR2IDX
from models.hierarchical_intent_model import HierarchicalIntentModel
from models.intent_model import EMGIntentModel
from models.primitive_intent_model import PrimitiveEMGIntentModel
from models.sequence_intent_model import SequenceEMGIntentModel
from scripts.evaluate_calibrated import _support_query_indices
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
