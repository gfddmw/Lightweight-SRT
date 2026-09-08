import random
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.student_model import train_cslt


class NativeCoSignKDMappingTest(unittest.TestCase):
    def test_native_frame_mapping_does_not_require_corrnet_dictionary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            student_vocab = Path(temp_dir) / "gloss_vocab.json"
            student_vocab.write_text(
                json.dumps({"vocab": {"<PAD>": 0, "hello": 4}}),
                encoding="utf-8",
            )

            mapping = train_cslt.resolve_teacher_class_map(
                kd_type="native_frame",
                teacher_gloss_dict_path=Path(temp_dir) / "missing_corrnet.npy",
                student_vocab_path=student_vocab,
                student_blank=2004,
            )

            self.assertTrue(torch.equal(mapping, torch.arange(2005)))

    def test_native_path_mapping_does_not_require_corrnet_dictionary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            student_vocab = Path(temp_dir) / "gloss_vocab.json"
            student_vocab.write_text(
                json.dumps({"vocab": {"<PAD>": 0, "hello": 4}}),
                encoding="utf-8",
            )

            mapping = train_cslt.resolve_teacher_class_map(
                kd_type="native_ctc_path_posterior",
                teacher_gloss_dict_path=Path(temp_dir) / "missing_corrnet.npy",
                student_vocab_path=student_vocab,
                student_blank=2004,
            )

            self.assertTrue(torch.equal(mapping, torch.arange(2005)))


class TrainingReproducibilityTest(unittest.TestCase):
    def test_data_order_generator_is_independent_of_global_rng_consumption(self):
        self.assertTrue(
            hasattr(train_cslt, "make_data_order_generator"),
            "training comparisons need a dedicated DataLoader RNG",
        )
        first_generator = train_cslt.make_data_order_generator(42)
        first_order = torch.randperm(100, generator=first_generator)

        torch.manual_seed(999)
        torch.rand(1000)

        second_generator = train_cslt.make_data_order_generator(42)
        second_order = torch.randperm(100, generator=second_generator)
        self.assertTrue(torch.equal(first_order, second_order))

    def test_set_random_seed_repeats_all_rng_streams(self):
        self.assertTrue(
            hasattr(train_cslt, "set_random_seed"),
            "train_cslt must expose a shared reproducibility helper",
        )

        train_cslt.set_random_seed(123)
        first = (random.random(), np.random.rand(), torch.rand(3))

        train_cslt.set_random_seed(123)
        second = (random.random(), np.random.rand(), torch.rand(3))

        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertTrue(torch.equal(first[2], second[2]))
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)


class FullModelCheckpointLoadingTest(unittest.TestCase):
    def test_loads_every_parameter_from_plain_state_dict(self):
        source = torch.nn.Sequential(
            torch.nn.Linear(3, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 2),
        )
        target = torch.nn.Sequential(
            torch.nn.Linear(3, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 2),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "model.pt"
            torch.save(source.state_dict(), checkpoint_path)

            returned = train_cslt.load_model_checkpoint(target, checkpoint_path)

        self.assertIs(returned, target)
        for source_value, target_value in zip(
            source.state_dict().values(),
            target.state_dict().values(),
        ):
            torch.testing.assert_close(source_value, target_value)

    def test_accepts_training_checkpoint_model_state_dict(self):
        source = torch.nn.Linear(3, 2)
        target = torch.nn.Linear(3, 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "epoch.pt"
            torch.save(
                {
                    "epoch": 10,
                    "model_state_dict": source.state_dict(),
                    "optimizer_state_dict": {"ignored": True},
                },
                checkpoint_path,
            )

            train_cslt.load_model_checkpoint(target, checkpoint_path)

        torch.testing.assert_close(source.weight, target.weight)
        torch.testing.assert_close(source.bias, target.bias)

    def test_can_initialize_only_new_mphf_lite_tensors_from_an_old_model(self):
        class ModelWithMPHF(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Linear(3, 2)
                self.mphf_lite = torch.nn.Linear(2, 2)

        source = ModelWithMPHF()
        target = ModelWithMPHF()
        original_mphf = {
            name: value.clone()
            for name, value in target.mphf_lite.state_dict().items()
        }
        old_state = {
            name: value
            for name, value in source.state_dict().items()
            if not name.startswith("mphf_lite.")
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "old_holistic77.pt"
            torch.save(old_state, checkpoint_path)
            train_cslt.load_model_checkpoint(
                target,
                checkpoint_path,
                allowed_missing_prefixes=("mphf_lite.",),
            )

        torch.testing.assert_close(target.base.weight, source.base.weight)
        torch.testing.assert_close(target.base.bias, source.base.bias)
        for name, value in target.mphf_lite.state_dict().items():
            torch.testing.assert_close(value, original_mphf[name])

    def test_holistic77_wlasl_initialization_updates_only_hand_backbones(self):
        from src.student_model.architecture.cslt_model import CSLTModel
        from src.student_model.architecture.four_part_stgcn import (
            FourPartMultiStreamSTGCN,
        )
        from src.student_model.architecture.multi_stream_stgcn import (
            MultiStreamSTGCN,
        )

        tiny_channels = [4] * 10
        source_encoder = MultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            graph_args={"layout": "openpose", "strategy": "spatial"},
            channel_cfg=tiny_channels,
        )
        with torch.no_grad():
            source_encoder.joint_net.data_bn.weight.fill_(7.0)
            source_encoder.bone_net.data_bn.weight.fill_(8.0)
            source_encoder.motion_net.data_bn.weight.fill_(9.0)
        target_encoder = FourPartMultiStreamSTGCN(
            num_class=5,
            in_channels=3,
            hand_channel_cfg=tiny_channels,
            auxiliary_channel_cfg=tiny_channels,
        )
        target = CSLTModel(
            encoder=target_encoder,
            in_channels=12,
            out_channels=8,
            num_classes=5,
        )
        before = {
            key: value.detach().clone()
            for key, value in target.state_dict().items()
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "wlasl.pt"
            torch.save(source_encoder.state_dict(), checkpoint_path)
            train_cslt.load_pretrained_weights(target, checkpoint_path)

        after = target.state_dict()
        for stream, expected_value in (
            ("joint", 7.0),
            ("bone", 8.0),
            ("motion", 9.0),
        ):
            key = f"encoder.{stream}_net.hand_net.data_bn.weight"
            self.assertTrue(torch.all(after[key] == expected_value))
        changed = {
            key
            for key in after
            if not torch.equal(before[key], after[key])
        }
        self.assertTrue(changed)
        self.assertTrue(
            all(".hand_net." in key for key in changed),
            f"non-hand tensors changed: {sorted(changed)}",
        )


class Holistic77D3TransferTest(unittest.TestCase):
    @staticmethod
    def _make_models():
        from src.student_model.architecture.cslt_model import CSLTModel
        from src.student_model.architecture.four_part_stgcn import (
            FourPartMultiStreamSTGCN,
        )
        from src.student_model.architecture.multi_stream_stgcn import (
            MultiStreamSTGCN,
        )

        channels = [4] * 10
        source = CSLTModel(
            encoder=MultiStreamSTGCN(
                num_class=5,
                in_channels=3,
                graph_args={"layout": "openpose", "strategy": "spatial"},
                channel_cfg=channels,
            ),
            in_channels=12,
            out_channels=16,
            num_classes=7,
        )
        target = CSLTModel(
            encoder=FourPartMultiStreamSTGCN(
                num_class=5,
                in_channels=3,
                hand_channel_cfg=channels,
                auxiliary_channel_cfg=channels,
            ),
            in_channels=12,
            out_channels=16,
            num_classes=7,
        )
        return source, target

    def test_transfers_hand_streams_and_task_head_without_overwriting_new_parts(self):
        source, target = self._make_models()
        with torch.no_grad():
            for index, value in enumerate(source.state_dict().values(), start=1):
                value.fill_(index % 11)
        body_before = {
            key: value.clone()
            for key, value in target.state_dict().items()
            if ".body_net." in key or ".face_net." in key
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "hand42_d3.pt"
            torch.save(source.state_dict(), checkpoint_path)
            returned = train_cslt.load_hand42_checkpoint_into_holistic77(
                target,
                checkpoint_path,
            )

        self.assertIs(returned, target)
        target_state = target.state_dict()
        source_state = source.state_dict()
        for stream in ("joint_net", "bone_net", "motion_net"):
            source_key = f"encoder.{stream}.data_bn.weight"
            target_key = f"encoder.{stream}.hand_net.data_bn.weight"
            torch.testing.assert_close(target_state[target_key], source_state[source_key])
        direct_keys = [
            key
            for key in source_state
            if key.startswith("temporal_adapter.") or key.startswith("ctc_head.")
        ]
        self.assertTrue(direct_keys)
        for key in direct_keys:
            torch.testing.assert_close(target_state[key], source_state[key])
        for key, value in body_before.items():
            torch.testing.assert_close(target_state[key], value)


class Holistic77TransferOptimizerTest(unittest.TestCase):
    @staticmethod
    def _make_model():
        class PartStream(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hand_net = torch.nn.Linear(2, 2)
                self.body_net = torch.nn.Linear(2, 2)
                self.face_net = torch.nn.Linear(2, 2)
                self.residual_gates = torch.nn.Parameter(torch.zeros(2))

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.joint_net = PartStream()
                self.bone_net = PartStream()
                self.motion_net = PartStream()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = Encoder()
                self.temporal_adapter = torch.nn.Linear(2, 2)
                self.ctc_head = torch.nn.Linear(2, 2)

        return Model()

    def test_freeze_stage_keeps_only_new_body_face_and_residual_trainable(self):
        model = self._make_model()

        train_cslt.set_holistic77_transferred_trainable(model, False)

        trainable = {
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.assertTrue(trainable)
        self.assertEqual(
            {
                "encoder.joint_net.residual_gates",
                "encoder.bone_net.residual_gates",
                "encoder.motion_net.residual_gates",
            }.intersection(trainable),
            {
                "encoder.joint_net.residual_gates",
                "encoder.bone_net.residual_gates",
                "encoder.motion_net.residual_gates",
            },
        )
        self.assertTrue(all(
            ".body_net." in name
            or ".face_net." in name
            or name.endswith(".residual_gates")
            for name in trainable
        ))

    def test_split_optimizer_uses_low_lr_for_transferred_parameters(self):
        model = self._make_model()

        optimizer, parameters = train_cslt.build_optimizer(
            model=model,
            optimizer_name="adamw",
            lr=1e-4,
            encoder_lr_scale=1.0,
            weight_decay=1e-4,
            holistic77_split_lr=True,
            transferred_lr_scale=0.05,
        )

        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual(set(groups), {"transferred", "new"})
        self.assertAlmostEqual(groups["transferred"]["lr"], 5e-6)
        self.assertAlmostEqual(groups["new"]["lr"], 1e-4)
        new_parameter_ids = {id(parameter) for parameter in groups["new"]["params"]}
        self.assertTrue(all(
            id(stream.residual_gates) in new_parameter_ids
            for stream in (
                model.encoder.joint_net,
                model.encoder.bone_net,
                model.encoder.motion_net,
            )
        ))
        self.assertEqual(
            len(parameters),
            len({id(parameter) for parameter in model.parameters()}),
        )


class FullTrainingResumeTest(unittest.TestCase):
    @staticmethod
    def _make_training_components():
        model = torch.nn.Linear(3, 2)
        feature_module = torch.nn.Linear(2, 4)
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(feature_module.parameters()),
            lr=1e-3,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=1,
        )
        early_stopping = train_cslt.DevWEREarlyStopping(
            patience=4,
            min_delta=0.1,
        )
        return model, feature_module, optimizer, scheduler, early_stopping

    def test_restores_all_training_state_and_next_epoch(self):
        source = self._make_training_components()
        source_model, source_feature, source_optimizer, source_scheduler, source_early = source
        loss = source_model(torch.randn(2, 3)).sum() + source_feature(
            torch.randn(2, 2)
        ).sum()
        loss.backward()
        source_optimizer.step()
        source_scheduler.step(40.0)
        source_early.step(40.0)
        source_early.step(40.5)
        source_generator = train_cslt.make_data_order_generator(42)
        torch.randperm(20, generator=source_generator)

        checkpoint = {
            "epoch": 10,
            "model_state_dict": source_model.state_dict(),
            "optimizer_state_dict": source_optimizer.state_dict(),
            "scheduler_state_dict": source_scheduler.state_dict(),
            "feature_kd_module_state_dict": source_feature.state_dict(),
            "feature_projector_state_dict": None,
            "auxiliary_ctc_head_state_dict": None,
            # Checkpoints written before checkpoint_version=2 stored NumPy
            # scalars; resume must keep weights_only=True and still load them.
            "best_loss": np.float64(0.45),
            "best_dev_wer": 39.5,
            "early_stopping_state_dict": source_early.state_dict(),
            "random_state": train_cslt.capture_random_state(source_generator),
            "data_order_generator_state": source_generator.get_state(),
            "run_metadata": {
                "feature_kd_loss": "multi_branch_cosine",
                "feature_kd_weight": 0.005,
            },
        }

        target = self._make_training_components()
        target_model, target_feature, target_optimizer, target_scheduler, target_early = target
        target_generator = train_cslt.make_data_order_generator(999)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "epoch_10.pt"
            torch.save(checkpoint, checkpoint_path)
            restored = train_cslt.restore_training_checkpoint(
                checkpoint_path,
                model=target_model,
                optimizer=target_optimizer,
                scheduler=target_scheduler,
                scaler=None,
                feature_kd_module=target_feature,
                feature_projector=None,
                auxiliary_ctc_head=None,
                early_stopping=target_early,
                data_order_generator=target_generator,
                current_run_metadata={
                    "feature_kd_loss": "multi_branch_cosine",
                    "feature_kd_weight": 0.005,
                },
            )

        self.assertEqual(restored["start_epoch"], 10)
        self.assertEqual(restored["best_loss"], 0.45)
        self.assertTrue(
            math.isinf(restored["best_ctc_loss"]),
            "legacy checkpoints without a CTC metric need a fresh baseline",
        )
        self.assertEqual(restored["best_dev_wer"], 39.5)
        self.assertEqual(target_early.best_wer, 40.0)
        self.assertEqual(target_early.bad_evaluations, 1)
        target_optimizer_state = target_optimizer.state_dict()
        source_optimizer_state = source_optimizer.state_dict()
        self.assertEqual(
            target_optimizer_state["param_groups"],
            source_optimizer_state["param_groups"],
        )
        self.assertEqual(
            set(target_optimizer_state["state"]),
            set(source_optimizer_state["state"]),
        )
        for parameter_id, source_parameter_state in source_optimizer_state["state"].items():
            target_parameter_state = target_optimizer_state["state"][parameter_id]
            self.assertEqual(
                set(target_parameter_state),
                set(source_parameter_state),
            )
            for key, source_value in source_parameter_state.items():
                target_value = target_parameter_state[key]
                if torch.is_tensor(source_value):
                    torch.testing.assert_close(target_value, source_value)
                else:
                    self.assertEqual(target_value, source_value)
        self.assertEqual(
            target_scheduler.state_dict(),
            source_scheduler.state_dict(),
        )
        self.assertTrue(
            torch.equal(target_generator.get_state(), source_generator.get_state())
        )
        for source_value, target_value in zip(
            source_model.state_dict().values(),
            target_model.state_dict().values(),
        ):
            torch.testing.assert_close(source_value, target_value)
        for source_value, target_value in zip(
            source_feature.state_dict().values(),
            target_feature.state_dict().values(),
        ):
            torch.testing.assert_close(source_value, target_value)

    def test_resume_rejects_incompatible_distillation_structure(self):
        model, feature, optimizer, scheduler, early_stopping = (
            self._make_training_components()
        )
        checkpoint = {
            "epoch": 10,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "feature_kd_module_state_dict": feature.state_dict(),
            "run_metadata": {"feature_kd_loss": "multi_branch_cosine"},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "epoch_10.pt"
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "feature_kd_loss"):
                train_cslt.restore_training_checkpoint(
                    checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=None,
                    feature_kd_module=feature,
                    feature_projector=None,
                    auxiliary_ctc_head=None,
                    early_stopping=early_stopping,
                    data_order_generator=train_cslt.make_data_order_generator(42),
                    current_run_metadata={"feature_kd_loss": "cosine"},
                )

    def test_legacy_best_ctc_loss_uses_ctc_not_total_loss(self):
        self.assertEqual(
            train_cslt.best_ctc_loss_from_checkpoint(
                {
                    "best_loss": 0.2,
                    "ctc_loss": 0.7,
                }
            ),
            0.7,
        )
        self.assertEqual(
            train_cslt.best_ctc_loss_from_checkpoint(
                {
                    "best_loss": 0.2,
                    "ctc_loss": 0.7,
                    "best_ctc_loss": 0.6,
                }
            ),
            0.6,
        )
        self.assertTrue(
            math.isinf(
                train_cslt.best_ctc_loss_from_checkpoint(
                    {"best_loss": 0.2}
                )
            )
        )

    def test_resume_normalizes_legacy_blank_aware_kd_metadata(self):
        checkpoint_metadata = {
            "distillation_recipe": "sequence_soft_ctc_kd_v1",
            "distillation_recipe_values": {
                "kd_type": "sequence_soft_ctc",
            },
            "kd_exclude_blank": True,
        }
        current_metadata = {
            "kd_type": "blank_aware_frame",
            "kd_blank_mode": "downweighted",
            "kd_exclude_blank": False,
        }

        with self.assertWarnsRegex(RuntimeWarning, "legacy KD metadata"):
            train_cslt._validate_resume_metadata(
                checkpoint_metadata,
                current_metadata,
            )

    def test_resume_rejects_legacy_blank_reward_c2st_objective(self):
        with self.assertRaisesRegex(
            ValueError,
            "c2st_calibration_objective",
        ):
            train_cslt._validate_resume_metadata(
                {"c2st_type": "full"},
                {
                    "c2st_type": "full",
                    "c2st_calibration_objective": "gt_nll_edit_risk_v2",
                },
            )

    def test_restores_python_numpy_torch_and_data_order_rng(self):
        train_cslt.set_random_seed(123)
        generator = train_cslt.make_data_order_generator(123)
        state = train_cslt.capture_random_state(generator)

        expected = (
            random.random(),
            np.random.rand(),
            torch.rand(3),
            torch.randperm(20, generator=generator),
        )
        random.random()
        np.random.rand()
        torch.rand(10)
        torch.randperm(20, generator=generator)

        train_cslt.restore_random_state(state, generator)
        actual = (
            random.random(),
            np.random.rand(),
            torch.rand(3),
            torch.randperm(20, generator=generator),
        )

        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])
        torch.testing.assert_close(actual[2], expected[2])
        self.assertTrue(torch.equal(actual[3], expected[3]))

    def test_checkpoint_payload_is_safe_for_weights_only_loading(self):
        payload = {
            "loss": np.float64(0.5),
            "branch_losses": {
                "joint": np.float32(0.25),
            },
            "random_state": train_cslt.capture_random_state(
                train_cslt.make_data_order_generator(42)
            ),
        }

        safe_payload = train_cslt.make_weights_only_safe(payload)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "safe.pt"
            torch.save(safe_payload, checkpoint_path)
            loaded = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

        self.assertIsInstance(loaded["loss"], float)
        self.assertIsInstance(loaded["branch_losses"]["joint"], float)

    def test_batch_checkpoint_resumes_same_epoch_at_next_batch(self):
        epoch_start_state = train_cslt.make_data_order_generator(17).get_state()
        epoch_statistics = {
            "losses": [1.25, 0.75],
            "ctc_losses": [0.8, 0.6],
        }
        checkpoint = {
            "checkpoint_scope": "batch",
            "epoch": 2,
            "epoch_index": 2,
            "next_batch_index": 512,
            "epoch_start_data_order_generator_state": epoch_start_state,
            "epoch_statistics": epoch_statistics,
        }

        loop_state = train_cslt.training_loop_state_from_checkpoint(checkpoint)

        self.assertEqual(loop_state["start_epoch"], 2)
        self.assertEqual(loop_state["resume_batch_index"], 512)
        self.assertTrue(
            torch.equal(
                loop_state["epoch_start_data_order_generator_state"],
                epoch_start_state,
            )
        )
        self.assertEqual(loop_state["epoch_statistics"], epoch_statistics)

    def test_epoch_checkpoint_still_resumes_at_next_epoch(self):
        loop_state = train_cslt.training_loop_state_from_checkpoint({"epoch": 4})

        self.assertEqual(loop_state["start_epoch"], 4)
        self.assertEqual(loop_state["resume_batch_index"], 0)
        self.assertIsNone(loop_state["epoch_start_data_order_generator_state"])
        self.assertIsNone(loop_state["epoch_statistics"])

    def test_batch_checkpoint_interval_must_match_optimizer_boundary(self):
        train_cslt.validate_batch_checkpoint_interval(
            interval=512,
            accumulation_steps=16,
        )
        train_cslt.validate_batch_checkpoint_interval(
            interval=0,
            accumulation_steps=16,
        )
        with self.assertRaisesRegex(ValueError, "multiple"):
            train_cslt.validate_batch_checkpoint_interval(
                interval=510,
                accumulation_steps=16,
            )

    def test_atomic_checkpoint_save_is_weights_only_loadable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "batch_latest.pt"
            train_cslt.atomic_save_checkpoint(
                {"checkpoint_version": 4, "loss": np.float64(0.5)},
                checkpoint_path,
            )
            loaded = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

            self.assertEqual(loaded["checkpoint_version"], 4)
            self.assertEqual(loaded["loss"], 0.5)
            self.assertFalse(checkpoint_path.with_suffix(".pt.tmp").exists())

    def test_restores_dual_auxiliary_heads_and_c2st_decoder(self):
        def components():
            model = torch.nn.Linear(3, 2)
            heads = torch.nn.ModuleDict({
                "encoder": torch.nn.Linear(2, 4),
                "adapter": torch.nn.Linear(2, 4),
            })
            decoder = torch.nn.Linear(4, 5)
            optimizer = torch.optim.Adam(
                list(model.parameters())
                + list(heads.parameters())
                + list(decoder.parameters()),
                lr=1e-3,
            )
            return model, heads, decoder, optimizer

        source_model, source_heads, source_decoder, source_optimizer = components()
        source_loss = (
            source_model(torch.randn(2, 3)).sum()
            + source_heads["encoder"](torch.randn(2, 2)).sum()
            + source_heads["adapter"](torch.randn(2, 2)).sum()
            + source_decoder(torch.randn(2, 4)).sum()
        )
        source_loss.backward()
        source_optimizer.step()
        generator = train_cslt.make_data_order_generator(42)
        early_stopping = train_cslt.DevWEREarlyStopping()
        checkpoint = {
            "epoch": 4,
            "model_state_dict": source_model.state_dict(),
            "optimizer_state_dict": source_optimizer.state_dict(),
            "scheduler_state_dict": None,
            "scaler_state_dict": None,
            "auxiliary_ctc_head_state_dict": None,
            "auxiliary_ctc_heads_state_dict": source_heads.state_dict(),
            "c2st_decoder_state_dict": source_decoder.state_dict(),
            "best_loss": 1.0,
            "best_ctc_loss": 0.8,
            "best_dev_wer": 40.0,
            "early_stopping_state_dict": early_stopping.state_dict(),
            "random_state": train_cslt.capture_random_state(generator),
            "run_metadata": {
                "aux_ctc_encoder_weight": 0.03,
                "aux_ctc_adapter_weight": 0.05,
                "c2st_weight": 0.2,
            },
        }

        target_model, target_heads, target_decoder, target_optimizer = components()
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "epoch_4.pt"
            torch.save(checkpoint, checkpoint_path)
            restored = train_cslt.restore_training_checkpoint(
                checkpoint_path,
                model=target_model,
                optimizer=target_optimizer,
                scheduler=None,
                scaler=None,
                feature_kd_module=None,
                feature_projector=None,
                auxiliary_ctc_head=None,
                auxiliary_ctc_heads=target_heads,
                c2st_decoder=target_decoder,
                early_stopping=train_cslt.DevWEREarlyStopping(),
                data_order_generator=train_cslt.make_data_order_generator(9),
                current_run_metadata=checkpoint["run_metadata"],
            )

        self.assertEqual(restored["start_epoch"], 4)
        self.assertEqual(restored["best_ctc_loss"], 0.8)
        for source, target in (
            (source_model, target_model),
            (source_heads, target_heads),
            (source_decoder, target_decoder),
        ):
            for key, source_value in source.state_dict().items():
                torch.testing.assert_close(
                    source_value,
                    target.state_dict()[key],
                )


class FeatureKDTrainingIntegrationTest(unittest.TestCase):
    def test_ctc_primary_pcgrad_rejects_other_auxiliary_objectives(self):
        train_cslt.validate_ctc_primary_pcgrad_configuration(
            gradient_surgery="ctc_primary_pcgrad",
            kd_weight=0.005,
            auxiliary_weights={"feature_kd": 0.0, "self_kd": 0.0},
        )
        with self.assertRaisesRegex(ValueError, "feature_kd"):
            train_cslt.validate_ctc_primary_pcgrad_configuration(
                gradient_surgery="ctc_primary_pcgrad",
                kd_weight=0.005,
                auxiliary_weights={"feature_kd": 0.01, "self_kd": 0.0},
            )

    def test_ctc_primary_pcgrad_removes_only_conflicting_kd_component(self):
        parameter = torch.tensor([1.0, 2.0], requires_grad=True)
        ctc_loss = parameter[0]
        kd_loss = -parameter[0] + parameter[1]

        metrics = train_cslt.ctc_primary_pcgrad_backward(
            ctc_loss,
            kd_loss,
            [parameter],
            kd_weight=1.0,
            accumulation_divisor=1.0,
            gradient_scale=1.0,
        )

        # g_ctc=[1,0], g_kd=[-1,1].  CTC-primary asymmetric PCGrad
        # preserves g_ctc and removes only KD's [-1,0] conflict component.
        torch.testing.assert_close(parameter.grad, torch.tensor([1.0, 1.0]))
        self.assertTrue(metrics["conflict"])
        self.assertAlmostEqual(metrics["cosine_before"], -(2.0 ** -0.5), places=6)
        self.assertAlmostEqual(metrics["cosine_after"], 0.0, places=6)

    def test_ctc_primary_pcgrad_keeps_aligned_kd_and_accumulates_scaled_gradients(self):
        parameter = torch.tensor([1.0, 2.0], requires_grad=True)
        parameter.grad = torch.tensor([3.0, 4.0])
        ctc_loss = parameter.sum()
        kd_loss = 2.0 * parameter.sum()

        metrics = train_cslt.ctc_primary_pcgrad_backward(
            ctc_loss,
            kd_loss,
            [parameter],
            kd_weight=0.5,
            accumulation_divisor=2.0,
            gradient_scale=4.0,
        )

        # Per sample-window combined gradient is [1,1]; GradScaler-compatible
        # scaling adds [4,4] without discarding an earlier accumulated batch.
        torch.testing.assert_close(parameter.grad, torch.tensor([7.0, 8.0]))
        self.assertFalse(metrics["conflict"])
        self.assertAlmostEqual(metrics["cosine_before"], 1.0, places=6)
        self.assertAlmostEqual(metrics["cosine_after"], 1.0, places=6)

    def test_ctc_primary_pcgrad_initializes_grad_scaler_for_manual_backward(self):
        parameter = torch.tensor([1.0, 2.0], requires_grad=True)
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=True)

        train_cslt.ctc_primary_pcgrad_backward(
            parameter[0],
            -parameter[0] + parameter[1],
            [parameter],
            kd_weight=1.0,
            scaler=scaler,
        )

        # This raised "Attempted unscale_ but _scale is None" before the
        # PCGrad helper initialized GradScaler's lazy per-iteration state.
        scaler.unscale_(optimizer)
        torch.testing.assert_close(parameter.grad, torch.tensor([1.0, 1.0]))

    def test_gradient_alignment_metrics_report_conflict_without_mutating_grads(self):
        self.assertTrue(
            hasattr(train_cslt, "gradient_alignment_metrics"),
            "training must expose Feature KD gradient-conflict diagnostics",
        )
        parameter = torch.tensor([1.0, 2.0], requires_grad=True)
        ctc_loss = parameter.sum()
        feature_loss = -parameter.sum()

        metrics = train_cslt.gradient_alignment_metrics(
            ctc_loss,
            feature_loss,
            [parameter],
            loss_b_scale=0.25,
        )

        self.assertIsNotNone(metrics)
        self.assertAlmostEqual(metrics["cosine"], -1.0, places=6)
        self.assertAlmostEqual(
            metrics["weighted_feature_to_ctc_ratio"],
            0.25,
            places=6,
        )
        self.assertAlmostEqual(metrics["ctc_norm"], 2 ** 0.5, places=6)
        self.assertAlmostEqual(metrics["feature_norm"], (2 ** 0.5) * 0.25, places=6)
        self.assertIsNone(parameter.grad)

    def test_feature_kd_warmup_schedule(self):
        schedule = train_cslt.feature_kd_weight_for_epoch
        self.assertEqual(schedule(0.01, epoch_index=0, warmup_epochs=1), 0.0)
        self.assertEqual(schedule(0.01, epoch_index=1, warmup_epochs=1), 0.01)
        self.assertEqual(schedule(0.01, epoch_index=0, warmup_epochs=2), 0.0)
        self.assertAlmostEqual(schedule(0.01, epoch_index=1, warmup_epochs=2), 0.005)
        self.assertEqual(schedule(0.01, epoch_index=2, warmup_epochs=2), 0.01)

    def test_feature_kd_can_decay_after_warmup(self):
        schedule = train_cslt.feature_kd_weight_for_epoch
        actual = [
            schedule(
                0.05,
                epoch_index=epoch_index,
                warmup_epochs=3,
                total_epochs=10,
                decay_start_epoch=6,
                final_weight=0.0,
            )
            for epoch_index in range(10)
        ]

        expected = [
            0.0,
            0.05 / 3,
            0.10 / 3,
            0.05,
            0.05,
            0.05,
            0.0375,
            0.025,
            0.0125,
            0.0,
        ]
        for value, target in zip(actual, expected):
            self.assertAlmostEqual(value, target)

    def test_feature_kd_decay_schedule_rejects_invalid_configuration(self):
        schedule = train_cslt.feature_kd_weight_for_epoch

        with self.assertRaises(ValueError):
            schedule(
                0.05,
                epoch_index=0,
                warmup_epochs=3,
                decay_start_epoch=6,
                final_weight=0.0,
            )
        with self.assertRaises(ValueError):
            schedule(
                0.05,
                epoch_index=0,
                warmup_epochs=3,
                total_epochs=10,
                decay_start_epoch=3,
                final_weight=0.0,
            )
        with self.assertRaises(ValueError):
            schedule(
                0.05,
                epoch_index=0,
                warmup_epochs=3,
                total_epochs=10,
                decay_start_epoch=6,
                final_weight=0.06,
            )

    def test_prepare_input_returns_teacher_features(self):
        batch = {
            "joints": torch.zeros(1, 3, 4, 42, 1),
            "bones": torch.zeros(1, 3, 4, 42, 1),
            "motion": torch.zeros(1, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
            "teacher_feats": torch.ones(1, 2, 1024),
            "teacher_logits": torch.ones(1, 2, 2001),
            "teacher_lengths": torch.tensor([2]),
        }

        prepared = train_cslt.prepare_input(batch, torch.device("cpu"))

        self.assertEqual(len(prepared), 9)
        self.assertIs(prepared[6], batch["teacher_feats"])
        self.assertIs(prepared[7], batch["teacher_logits"])

    def test_prepare_input_skips_disabled_teacher_tensor_transfers(self):
        batch = {
            "joints": torch.zeros(1, 3, 4, 42, 1),
            "bones": torch.zeros(1, 3, 4, 42, 1),
            "motion": torch.zeros(1, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
            "teacher_feats": torch.ones(1, 2, 1024),
            "teacher_logits": torch.ones(1, 2, 2001),
            "teacher_lengths": torch.tensor([2]),
        }

        prepared = train_cslt.prepare_input(
            batch,
            torch.device("cpu"),
            load_teacher_features=False,
            load_teacher_logits=True,
        )

        self.assertIsNone(prepared[6])
        self.assertIs(prepared[7], batch["teacher_logits"])

    def test_prepare_input_preserves_holistic77_graph(self):
        batch = {
            "joints": torch.zeros(1, 3, 4, 77, 1),
            "bones": torch.zeros(1, 3, 4, 77, 1),
            "motion": torch.zeros(1, 3, 4, 77, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
            "teacher_feats": torch.ones(1, 2, 1024),
            "teacher_logits": torch.ones(1, 2, 2001),
            "teacher_lengths": torch.tensor([2]),
        }

        prepared = train_cslt.prepare_input(
            batch,
            torch.device("cpu"),
            skeleton_layout="holistic77",
        )

        self.assertEqual(tuple(prepared[0].shape), (1, 3, 4, 77, 1))
        self.assertIs(prepared[0], batch["joints"])

    def test_prepare_input_rejects_layout_point_mismatch(self):
        batch = {
            "joints": torch.zeros(1, 3, 4, 42, 1),
            "bones": torch.zeros(1, 3, 4, 42, 1),
            "motion": torch.zeros(1, 3, 4, 42, 1),
            "input_lengths": torch.tensor([4]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
            "teacher_feats": torch.ones(1, 2, 1024),
            "teacher_logits": torch.ones(1, 2, 2001),
            "teacher_lengths": torch.tensor([2]),
        }

        with self.assertRaisesRegex(ValueError, "holistic77"):
            train_cslt.prepare_input(
                batch,
                torch.device("cpu"),
                skeleton_layout="holistic77",
            )

    def test_cli_exposes_feature_kd_and_smoke_parameters(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "src/student_model/train_cslt.py", "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--feature_kd_weight", result.stdout)
        self.assertIn("--feature_kd_loss", result.stdout)
        self.assertIn("--feature_kd_warmup_epochs", result.stdout)
        self.assertIn("--feature_kd_projector", result.stdout)
        self.assertIn("--feature_kd_projector_hidden_dim", result.stdout)
        self.assertIn("--feature_kd_adapter_hidden_dim", result.stdout)
        self.assertIn("--feature_kd_sp_weight", result.stdout)
        self.assertIn("wlasl_hint", result.stdout)
        self.assertIn("multi_branch_cosine", result.stdout)
        self.assertIn("multi_branch_mda", result.stdout)
        self.assertIn("--max_train_batches", result.stdout)
        self.assertIn("--batch_checkpoint_interval", result.stdout)
        self.assertIn("--eval_interval", result.stdout)
        self.assertIn("--eval_batch_size", result.stdout)
        self.assertIn("--aux_ctc_weight", result.stdout)
        self.assertIn("--load_model_checkpoint", result.stdout)
        self.assertIn("--resume_checkpoint", result.stdout)
        self.assertIn("--aux_ctc_encoder_weight", result.stdout)
        self.assertIn("--aux_ctc_adapter_weight", result.stdout)
        self.assertIn("--aux_ctc_decay_start_epoch", result.stdout)
        self.assertIn("--aux_ctc_decay_end_epoch", result.stdout)
        self.assertIn("--self_kd_weight", result.stdout)
        self.assertIn("--self_kd_temperature", result.stdout)
        self.assertIn("--self_kd_warmup_epochs", result.stdout)
        self.assertIn("--self_kd_decay_start_epoch", result.stdout)
        self.assertIn("--self_kd_final_weight", result.stdout)
        self.assertIn("--c2st_weight", result.stdout)
        self.assertIn("--c2st_type", result.stdout)
        self.assertIn("--c2st_num_layers", result.stdout)
        self.assertIn("--c2st_consistency_weight", result.stdout)
        self.assertIn("--c2st_calibration_beam_width", result.stdout)
        self.assertIn("--c2st_language_model_checkpoint", result.stdout)
        self.assertIn("c2st_lite_aux2_v1", result.stdout)
        self.assertIn("full_c2st_path_kd_v1", result.stdout)
        self.assertIn("holistic77_path_self_kd_v1", result.stdout)
        self.assertIn("--skeleton_layout", result.stdout)
        self.assertIn("--skeleton_dir", result.stdout)


class LogitsKDWeightScheduleTest(unittest.TestCase):
    def test_schedule_supports_warmup_constant_phase_and_decay(self):
        schedule = train_cslt.kd_weight_for_epoch

        self.assertEqual(schedule(0.0, 1, 10), 0.0)
        self.assertEqual(schedule(0.03, 1, 10), 0.03)
        self.assertEqual(schedule(0.03, 1, 10, warmup_epochs=3), 0.0)
        self.assertAlmostEqual(schedule(0.03, 2, 10, warmup_epochs=3), 0.015)
        self.assertEqual(schedule(0.03, 3, 10, warmup_epochs=3), 0.03)
        self.assertEqual(
            schedule(
                0.03,
                8,
                10,
                warmup_epochs=3,
                decay_start_epoch=8,
                final_weight=0.01,
            ),
            0.03,
        )
        self.assertAlmostEqual(
            schedule(
                0.03,
                9,
                10,
                warmup_epochs=3,
                decay_start_epoch=8,
                final_weight=0.01,
            ),
            0.02,
        )
        self.assertEqual(
            schedule(
                0.03,
                10,
                10,
                warmup_epochs=3,
                decay_start_epoch=8,
                final_weight=0.01,
            ),
            0.01,
        )

    def test_schedule_rejects_invalid_configuration(self):
        schedule = train_cslt.kd_weight_for_epoch

        with self.assertRaises(ValueError):
            schedule(0.03, 0, 10)
        with self.assertRaises(ValueError):
            schedule(0.03, 1, 0)
        with self.assertRaises(ValueError):
            schedule(0.03, 1, 10, final_weight=0.04)
        with self.assertRaises(ValueError):
            schedule(0.03, 1, 10, warmup_epochs=3, decay_start_epoch=3)

    def test_self_kd_schedule_is_independent_from_external_kd(self):
        schedule = train_cslt.self_kd_weight_for_epoch

        self.assertEqual(
            schedule(0.01, 1, 12, warmup_epochs=2),
            0.0,
        )
        self.assertEqual(
            schedule(0.01, 2, 12, warmup_epochs=2),
            0.01,
        )
        self.assertEqual(
            schedule(
                0.01,
                12,
                12,
                warmup_epochs=2,
                decay_start_epoch=9,
                final_weight=0.0,
            ),
            0.0,
        )


class GradientAccumulationWindowTest(unittest.TestCase):
    def test_full_and_final_partial_windows_use_their_actual_size(self):
        window_size = train_cslt.gradient_accumulation_window_size

        self.assertEqual(window_size(0, total_batches=4601, steps=8), 8)
        self.assertEqual(window_size(4599, total_batches=4601, steps=8), 8)
        self.assertEqual(window_size(4600, total_batches=4601, steps=8), 1)
        self.assertEqual(window_size(8, total_batches=10, steps=8), 2)
        self.assertEqual(window_size(9, total_batches=10, steps=8), 2)

    def test_best_fallback_checkpoint_is_selected_by_ctc_loss(self):
        best, updated = train_cslt.update_best_ctc_loss(
            current_ctc_loss=1.2,
            best_ctc_loss=1.0,
        )
        self.assertEqual(best, 1.0)
        self.assertFalse(updated)

        best, updated = train_cslt.update_best_ctc_loss(
            current_ctc_loss=0.9,
            best_ctc_loss=1.0,
        )
        self.assertEqual(best, 0.9)
        self.assertTrue(updated)


class AuxiliaryCTCWeightScheduleTest(unittest.TestCase):
    def test_two_level_scale_stays_constant_then_decays(self):
        schedule = train_cslt.auxiliary_ctc_scale_for_epoch

        self.assertEqual(schedule(1, 10, 8, 0.0), 1.0)
        self.assertEqual(schedule(8, 10, 8, 0.0), 1.0)
        self.assertEqual(schedule(9, 10, 8, 0.0), 0.5)
        self.assertEqual(schedule(10, 10, 8, 0.0), 0.0)

    def test_extended_resume_does_not_reenable_finished_auxiliary_ctc(self):
        schedule = train_cslt.auxiliary_ctc_scale_for_epoch

        self.assertEqual(
            schedule(
                11,
                15,
                decay_start_epoch=8,
                decay_end_epoch=10,
                final_scale=0.0,
            ),
            0.0,
        )


class HyperSignTrainingIntegrationTest(unittest.TestCase):
    def test_part_heads_are_applied_to_all_holistic_features(self):
        heads = torch.nn.ModuleDict({
            f"part_{name}": torch.nn.Linear(6, 9)
            for name in ("body", "left_hand", "right_hand", "face")
        })
        outputs = {
            "encoder_feat": torch.randn(2, 5, 6),
            "adapted_feat": torch.randn(2, 5, 8),
            "part_features": {
                name: torch.randn(2, 5, 6)
                for name in ("body", "left_hand", "right_hand", "face")
            },
        }

        auxiliary_logits, c2st_loss = (
            train_cslt.compute_training_auxiliary_outputs(
                outputs,
                auxiliary_ctc_heads=heads,
            )
        )

        self.assertIsNone(c2st_loss)
        self.assertEqual(set(auxiliary_logits), set(heads))
        for logits in auxiliary_logits.values():
            self.assertEqual(tuple(logits.shape), (2, 5, 9))

    def test_hypersign_options_require_holistic77(self):
        with self.assertRaisesRegex(ValueError, "holistic77"):
            train_cslt.validate_hypersign_training_options(
                skeleton_layout="hand42",
                part_ctc_weight=0.2,
                uacd_weight=0.05,
                confidence_temperature=1.0,
                distillation_temperature=2.0,
            )

    def test_hypersign_options_accept_positive_temperatures(self):
        train_cslt.validate_hypersign_training_options(
            skeleton_layout="holistic77",
            part_ctc_weight=0.2,
            uacd_weight=0.05,
            confidence_temperature=1.0,
            distillation_temperature=2.0,
        )

    def test_mphf_lite_requires_holistic77_and_valid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "holistic77"):
            train_cslt.validate_mphf_lite_options(
                enabled=True,
                skeleton_layout="hand42",
                bottleneck_dim=96,
                part_dropout=0.1,
            )
        with self.assertRaisesRegex(ValueError, "bottleneck"):
            train_cslt.validate_mphf_lite_options(
                enabled=True,
                skeleton_layout="holistic77",
                bottleneck_dim=0,
                part_dropout=0.1,
            )
        train_cslt.validate_mphf_lite_options(
            enabled=True,
            skeleton_layout="holistic77",
            bottleneck_dim=96,
            part_dropout=0.1,
        )

    def test_mphf_lite_parameters_use_the_new_holistic77_lr_group(self):
        self.assertTrue(
            train_cslt._is_holistic77_new_parameter(
                "mphf_lite.input_projection.weight"
            )
        )


class DistillationRecipeTest(unittest.TestCase):
    def test_dual_teacher_advantage_recipe_disables_all_frame_aligned_kd(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_dual_teacher_advantage_nbest_kd_v1"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["kd_weight"], 0.0)
        self.assertEqual(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["self_kd_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_encoder_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_adapter_weight"], 0.0)
        self.assertEqual(recipe["c2st_weight"], 0.0)
        self.assertGreater(recipe["sequence_kd_weight"], 0.0)
        self.assertEqual(recipe["sequence_kd_min_teacher_advantage"], 0.0)

    def test_training_cli_exposes_teacher_advantage_gate(self):
        result = subprocess.run(
            [sys.executable, "src/student_model/train_cslt.py", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=True,
        )

        self.assertIn("--sequence_kd_min_teacher_advantage", result.stdout)
        self.assertIn(
            "holistic77_dual_teacher_advantage_nbest_kd_v1",
            result.stdout,
        )

    def test_cosign_path_recipe_uses_native_vocabulary_and_decay_guard(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_cosign_path_kd_v1"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["kd_type"], "native_ctc_path_posterior")
        self.assertEqual(recipe["kd_weight"], 0.005)
        self.assertEqual(recipe["kd_temperature"], 1.0)
        self.assertEqual(recipe["kd_warmup_epochs"], 1)
        self.assertEqual(recipe["kd_decay_start_epoch"], 6)
        self.assertEqual(recipe["kd_final_weight"], 0.0)
        self.assertEqual(recipe["early_stopping_patience"], 4)
        self.assertEqual(recipe["early_stopping_start_epoch"], 7)
        self.assertEqual(recipe["epochs"], 10)

    def test_cosign_pcgrad_recipe_protects_ctc_from_conflicting_teacher_updates(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_cosign_path_kd_pcgrad_v1"
        )

        self.assertEqual(recipe["kd_type"], "native_ctc_path_posterior")
        self.assertEqual(recipe["kd_gradient_surgery"], "ctc_primary_pcgrad")
        self.assertEqual(recipe["kd_weight"], 0.005)
        self.assertEqual(recipe["epochs"], 10)

    def test_confidence_gated_hybrid_recipe_rebalances_all_kd_sources(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_corrnet_confidence_nbest_kd_v2"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["kd_type"], "corrnet_multilevel")
        self.assertEqual(recipe["kd_weight"], 0.0125)
        self.assertEqual(recipe["kd_warmup_epochs"], 5)
        self.assertEqual(recipe["kd_decay_start_epoch"], 9)
        self.assertEqual(recipe["kd_final_weight"], 0.0025)
        self.assertEqual(recipe["corrnet_min_teacher_confidence"], 0.55)
        self.assertEqual(recipe["corrnet_min_target_similarity"], 0.75)
        self.assertTrue(recipe["corrnet_confidence_weighted"])
        self.assertEqual(recipe["sequence_kd_weight"], 0.01)
        self.assertEqual(recipe["sequence_kd_warmup_epochs"], 5)
        self.assertEqual(recipe["feature_kd_weight"], 0.02)
        self.assertEqual(recipe["feature_kd_warmup_epochs"], 5)
        self.assertEqual(recipe["epochs"], 12)

    def test_corrnet_multilevel_recipe_uses_logits_features_and_no_nbest(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_corrnet_multilevel_kd_v1"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["kd_type"], "corrnet_multilevel")
        self.assertGreater(recipe["kd_weight"], 0.0)
        self.assertGreater(recipe["corrnet_frame_weight"], 0.0)
        self.assertGreater(recipe["corrnet_path_weight"], 0.0)
        self.assertGreater(recipe["corrnet_blank_weight"], 0.0)
        self.assertGreater(recipe["corrnet_peak_weight"], 0.0)
        self.assertGreater(recipe["corrnet_boundary_weight"], 0.0)
        self.assertEqual(recipe["feature_kd_loss"], "cosine")
        self.assertEqual(recipe["feature_kd_projector"], "mlp")
        self.assertGreater(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["sequence_kd_weight"], 0.0)
        self.assertEqual(recipe["self_kd_weight"], 0.0)
        self.assertEqual(recipe["hypersign_uacd_weight"], 0.0)
        self.assertEqual(recipe["c2st_weight"], 0.0)
        self.assertEqual(recipe["epochs"], 20)
        self.assertEqual(
            train_cslt.resolve_kd_blank_mode("corrnet_multilevel"),
            "full_posterior_and_temporal_cues",
        )

    def test_training_cli_exposes_corrnet_multilevel_component_weights(self):
        result = subprocess.run(
            [sys.executable, "src/student_model/train_cslt.py", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=True,
        )

        self.assertIn("corrnet_multilevel", result.stdout)
        self.assertIn("holistic77_corrnet_multilevel_kd_v1", result.stdout)
        self.assertIn("--corrnet_frame_weight", result.stdout)
        self.assertIn("--corrnet_path_weight", result.stdout)
        self.assertIn("--corrnet_blank_weight", result.stdout)
        self.assertIn("--corrnet_peak_weight", result.stdout)
        self.assertIn("--corrnet_boundary_weight", result.stdout)
        self.assertIn("--corrnet_min_teacher_confidence", result.stdout)
        self.assertIn("--corrnet_min_target_similarity", result.stdout)
        self.assertIn("--corrnet_confidence_weighted", result.stdout)
        self.assertIn("holistic77_corrnet_confidence_nbest_kd_v2", result.stdout)

    def test_nbest_sequence_recipe_is_isolated_and_training_only(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_nbest_sequence_kd_v1"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["sequence_kd_weight"], 0.02)
        self.assertEqual(recipe["sequence_kd_warmup_epochs"], 2)
        self.assertEqual(recipe["sequence_kd_decay_start_epoch"], 5)
        self.assertEqual(recipe["sequence_kd_final_weight"], 0.0)
        self.assertEqual(recipe["kd_weight"], 0.0)
        self.assertEqual(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["self_kd_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_encoder_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_adapter_weight"], 0.0)
        self.assertEqual(recipe["c2st_weight"], 0.0)
        self.assertEqual(recipe["epochs"], 6)

    def test_sequence_kd_schedule_is_independent_and_resumable(self):
        schedule = train_cslt.sequence_kd_weight_for_epoch

        self.assertEqual(schedule(0.02, 1, 6, warmup_epochs=2), 0.0)
        self.assertEqual(schedule(0.02, 2, 6, warmup_epochs=2), 0.02)
        self.assertEqual(
            schedule(
                0.02,
                6,
                6,
                warmup_epochs=2,
                decay_start_epoch=5,
                final_weight=0.0,
            ),
            0.0,
        )
        self.assertIn("sequence_kd_weight", train_cslt.RESUME_COMPATIBILITY_KEYS)
        self.assertIn("sequence_kd_cache_manifest_sha256", train_cslt.RESUME_COMPATIBILITY_KEYS)

    def test_training_cli_exposes_nbest_sequence_kd_options(self):
        result = subprocess.run(
            [sys.executable, "src/student_model/train_cslt.py", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=True,
        )

        self.assertIn("--sequence_kd_cache_root", result.stdout)
        self.assertIn("--sequence_kd_weight", result.stdout)
        self.assertIn("--sequence_kd_warmup_epochs", result.stdout)
        self.assertIn("holistic77_nbest_sequence_kd_v1", result.stdout)

    def test_blank_aware_frame_recipes_are_immutable_and_honestly_named(self):
        historical = train_cslt.get_distillation_recipe(
            "blank_aware_frame_kd_v1"
        )
        decayed = train_cslt.get_distillation_recipe(
            "blank_aware_frame_kd_v2_decay"
        )

        self.assertEqual(historical["kd_type"], "blank_aware_frame")
        self.assertEqual(historical["kd_weight"], 0.03)
        self.assertEqual(historical["kd_temperature"], 4.0)
        self.assertEqual(historical["kd_decay_start_epoch"], 0)
        self.assertIsNone(historical["kd_final_weight"])
        self.assertEqual(decayed["kd_type"], "blank_aware_frame")
        self.assertEqual(decayed["kd_weight"], 0.005)
        self.assertEqual(decayed["kd_decay_start_epoch"], 6)
        self.assertEqual(decayed["kd_final_weight"], 0.0)
        with self.assertRaisesRegex(ValueError, "Unknown distillation recipe"):
            train_cslt.get_distillation_recipe("sequence_soft_ctc_kd_v1")

    def test_kd_blank_mode_reports_effective_runtime_semantics(self):
        self.assertEqual(
            train_cslt.resolve_kd_blank_mode(
                "blank_aware_frame",
                kd_include_blank=False,
            ),
            "downweighted",
        )
        self.assertEqual(
            train_cslt.resolve_kd_blank_mode(
                "frame",
                kd_include_blank=False,
            ),
            "excluded",
        )
        self.assertEqual(
            train_cslt.resolve_kd_blank_mode(
                "frame",
                kd_include_blank=True,
            ),
            "included",
        )
        self.assertEqual(
            train_cslt.resolve_kd_blank_mode(
                "ctc_path_posterior",
                kd_include_blank=False,
            ),
            "target_conditioned_path_posterior",
        )
        self.assertEqual(
            train_cslt.resolve_kd_blank_mode(
                "native_ctc_path_posterior",
                kd_include_blank=False,
            ),
            "target_conditioned_path_posterior_student_native",
        )

    def test_holistic77_recipe_disables_all_unproven_auxiliary_losses(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_logits003_v1"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["kd_weight"], 0.03)
        self.assertEqual(recipe["aux_ctc_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_encoder_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_adapter_weight"], 0.0)
        self.assertEqual(recipe["c2st_weight"], 0.0)
        self.assertEqual(recipe["feature_kd_weight"], 0.0)
        self.assertNotIn("epochs", recipe)

    def test_c2st_lite_aux2_recipe_keeps_proven_logits_kd(self):
        recipe = train_cslt.get_distillation_recipe("c2st_lite_aux2_v1")

        self.assertEqual(recipe["kd_weight"], 0.03)
        self.assertEqual(recipe["kd_temperature"], 5.0)
        self.assertEqual(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_encoder_weight"], 0.03)
        self.assertEqual(recipe["aux_ctc_adapter_weight"], 0.05)
        self.assertEqual(recipe["aux_ctc_decay_start_epoch"], 8)
        self.assertEqual(recipe["aux_ctc_decay_end_epoch"], 10)
        self.assertEqual(recipe["aux_ctc_final_scale"], 0.0)
        self.assertEqual(recipe["c2st_weight"], 0.2)
        self.assertEqual(recipe["c2st_num_layers"], 2)
        self.assertEqual(recipe["epochs"], 10)

    def test_full_c2st_recipe_uses_true_path_kd_and_feature_kd(self):
        recipe = train_cslt.get_distillation_recipe(
            "full_c2st_path_kd_v1"
        )

        self.assertEqual(recipe["kd_type"], "ctc_path_posterior")
        self.assertEqual(recipe["kd_temperature"], 1.0)
        self.assertGreater(recipe["kd_weight"], 0.0)
        self.assertGreater(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["c2st_type"], "full")
        self.assertGreater(recipe["c2st_weight"], 0.0)
        self.assertGreater(recipe["c2st_calibration_beam_width"], 0)
        self.assertEqual(recipe["c2st_gloss_token_min_id"], 4)

    def test_path_self_kd_recipe_is_weak_isolated_and_training_only(self):
        recipe = train_cslt.get_distillation_recipe(
            "holistic77_path_self_kd_v1"
        )

        self.assertEqual(recipe["skeleton_layout"], "holistic77")
        self.assertEqual(recipe["kd_type"], "ctc_path_posterior")
        self.assertEqual(recipe["kd_weight"], 0.003)
        self.assertEqual(recipe["kd_temperature"], 1.0)
        self.assertEqual(recipe["kd_warmup_epochs"], 2)
        self.assertEqual(recipe["kd_decay_start_epoch"], 9)
        self.assertEqual(recipe["kd_final_weight"], 0.0)
        self.assertEqual(recipe["self_kd_weight"], 0.01)
        self.assertEqual(recipe["self_kd_temperature"], 1.0)
        self.assertEqual(recipe["self_kd_warmup_epochs"], 2)
        self.assertEqual(recipe["self_kd_decay_start_epoch"], 9)
        self.assertEqual(recipe["self_kd_final_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_encoder_weight"], 0.05)
        self.assertEqual(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["c2st_weight"], 0.0)
        self.assertEqual(recipe["epochs"], 12)

    def test_self_kd_requires_training_only_encoder_head(self):
        self.assertFalse(train_cslt.encoder_auxiliary_head_required(0.0, 0.0))
        self.assertTrue(train_cslt.encoder_auxiliary_head_required(0.05, 0.0))
        self.assertTrue(train_cslt.encoder_auxiliary_head_required(0.0, 0.01))
        self.assertIn("self_kd_weight", train_cslt.RESUME_COMPATIBILITY_KEYS)

    def test_precision_hint_recipe_reproduces_validated_single_variable_config(self):
        recipe = train_cslt.get_distillation_recipe("precision_hint_v1")

        self.assertEqual(recipe["kd_weight"], 0.03)
        self.assertEqual(recipe["kd_temperature"], 5.0)
        self.assertEqual(recipe["kd_warmup_epochs"], 0)
        self.assertEqual(recipe["kd_decay_start_epoch"], 0)
        self.assertIsNone(recipe["kd_final_weight"])
        self.assertEqual(recipe["feature_kd_weight"], 0.04)
        self.assertEqual(recipe["feature_kd_loss"], "wlasl_hint")
        self.assertEqual(recipe["feature_kd_warmup_epochs"], 3)
        self.assertEqual(recipe["feature_kd_sp_weight"], 5.0)
        self.assertEqual(recipe["spatial_augment_probability"], 0.0)

    def test_logits003_recipe_keeps_all_extra_objectives_disabled(self):
        recipe = train_cslt.get_distillation_recipe("logits003")

        self.assertEqual(recipe["kd_weight"], 0.03)
        self.assertEqual(recipe["feature_kd_weight"], 0.0)
        self.assertEqual(recipe["aux_ctc_weight"], 0.0)
        self.assertEqual(recipe["spatial_augment_probability"], 0.0)
        self.assertEqual(recipe["kd_warmup_epochs"], 0)
        self.assertEqual(recipe["kd_decay_start_epoch"], 0)

    def test_s2net_branch_recipe_is_a_single_controlled_change(self):
        recipe = train_cslt.get_distillation_recipe("s2net_branch_v1")

        self.assertEqual(recipe["kd_weight"], 0.03)
        self.assertEqual(recipe["kd_temperature"], 5.0)
        self.assertEqual(recipe["kd_warmup_epochs"], 0)
        self.assertEqual(recipe["feature_kd_weight"], 0.005)
        self.assertEqual(recipe["feature_kd_loss"], "multi_branch_cosine")
        self.assertEqual(recipe["feature_kd_warmup_epochs"], 3)
        self.assertEqual(recipe["feature_kd_sp_weight"], 0.0)
        self.assertEqual(recipe["spatial_augment_probability"], 0.0)
        self.assertEqual(recipe["epochs"], 10)

    def test_s2net_mda_recipe_changes_only_feature_projector_structure(self):
        baseline = train_cslt.get_distillation_recipe("s2net_branch_v1")
        recipe = train_cslt.get_distillation_recipe("s2net_mda_v2")

        self.assertEqual(recipe["feature_kd_loss"], "multi_branch_mda")
        self.assertEqual(recipe["feature_kd_weight"], 0.005)
        self.assertEqual(recipe["feature_kd_warmup_epochs"], 3)
        for key, value in baseline.items():
            if key != "feature_kd_loss":
                self.assertEqual(recipe[key], value, key)

    def test_s2net_mda_w05_recipe_changes_only_feature_weight(self):
        baseline = train_cslt.get_distillation_recipe("s2net_mda_v2")
        recipe = train_cslt.get_distillation_recipe("s2net_mda_w05_v3")

        self.assertEqual(recipe["feature_kd_weight"], 0.05)
        for key, value in baseline.items():
            if key != "feature_kd_weight":
                self.assertEqual(recipe[key], value, key)

    def test_s2net_quality_mda_recipe_changes_only_fusion_rule(self):
        baseline = train_cslt.get_distillation_recipe("s2net_mda_w05_v3")
        recipe = train_cslt.get_distillation_recipe("s2net_quality_mda_v4")

        self.assertEqual(
            recipe["feature_kd_loss"],
            "multi_branch_quality_mda",
        )
        self.assertEqual(recipe["feature_kd_branch_temperature"], 0.2)
        for key, value in baseline.items():
            if key != "feature_kd_loss":
                self.assertEqual(recipe[key], value, key)

    def test_s2net_quality_mda_decay_recipe_changes_only_feature_schedule(self):
        baseline = train_cslt.get_distillation_recipe("s2net_quality_mda_v4")
        recipe = train_cslt.get_distillation_recipe(
            "s2net_quality_mda_decay_v5"
        )

        self.assertEqual(recipe["feature_kd_decay_start_epoch"], 6)
        self.assertEqual(recipe["feature_kd_final_weight"], 0.0)
        for key, value in baseline.items():
            if key not in {
                "feature_kd_decay_start_epoch",
                "feature_kd_final_weight",
            }:
                self.assertEqual(recipe[key], value, key)

    def test_s2net_uniform_mda_late_decay_recipe_is_controlled(self):
        baseline = train_cslt.get_distillation_recipe("s2net_mda_w05_v3")
        recipe = train_cslt.get_distillation_recipe(
            "s2net_mda_late_decay_v6"
        )

        self.assertEqual(recipe["feature_kd_decay_start_epoch"], 8)
        self.assertEqual(recipe["feature_kd_final_weight"], 0.0)
        for key, value in baseline.items():
            if key not in {
                "feature_kd_decay_start_epoch",
                "feature_kd_final_weight",
            }:
                self.assertEqual(recipe[key], value, key)

    def test_unknown_recipe_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown distillation recipe"):
            train_cslt.get_distillation_recipe("experimental_mix")


class FullC2STTrainingIntegrationTest(unittest.TestCase):
    def test_training_auxiliary_dispatches_full_contextual_transducer(self):
        from src.student_model.architecture.c2st import (
            C2STContextualTransducer,
        )

        module = C2STContextualTransducer(
            local_visual_dim=6,
            global_visual_dim=8,
            num_classes=9,
            blank_id=8,
            d_model=12,
            language_num_layers=1,
            dropout=0.0,
            calibration_beam_width=0,
        )
        auxiliary_logits, c2st_loss = (
            train_cslt.compute_training_auxiliary_outputs(
                {
                    "encoder_feat": torch.randn(2, 5, 6),
                    "adapted_feat": torch.randn(2, 5, 8),
                },
                c2st_decoder=module,
                c2st_type="full",
                student_lengths=torch.tensor([5, 4]),
                gloss_ids=torch.tensor([[1, 2, 3], [2, 3, 0]]),
                gloss_lengths=torch.tensor([3, 2]),
            )
        )

        self.assertIsNone(auxiliary_logits)
        self.assertEqual(c2st_loss.ndim, 0)
        self.assertTrue(torch.isfinite(c2st_loss))
        self.assertIn("chunk_cst", module.last_diagnostics)


class PeriodicDevEvaluationTest(unittest.TestCase):
    def test_evaluation_runs_on_interval_and_final_epoch(self):
        self.assertTrue(hasattr(train_cslt, "should_run_dev_evaluation"))
        schedule = train_cslt.should_run_dev_evaluation

        self.assertFalse(schedule(epoch_number=9, total_epochs=80, interval=10))
        self.assertTrue(schedule(epoch_number=10, total_epochs=80, interval=10))
        self.assertTrue(schedule(epoch_number=80, total_epochs=80, interval=10))
        self.assertTrue(schedule(epoch_number=7, total_epochs=7, interval=10))
        self.assertFalse(schedule(epoch_number=7, total_epochs=7, interval=0))

    def test_ctc_metrics_are_primary_in_dual_dev_evaluation(self):
        ctc_metrics = {
            "wer": 42.3,
            "bleu_4": 31.0,
            "rouge_l": 66.2,
            "num_sentences": 1077,
        }
        c2st_metrics = {
            "wer": 100.0,
            "bleu_4": 0.0,
            "rouge_l": 0.0,
            "num_sentences": 1077,
        }

        primary, contextual = train_cslt.select_primary_dev_metrics(
            {"ctc": ctc_metrics, "c2st": c2st_metrics}
        )

        self.assertIs(primary, ctc_metrics)
        self.assertIs(contextual, c2st_metrics)

    def test_only_lower_dev_wer_replaces_best_checkpoint(self):
        self.assertTrue(hasattr(train_cslt, "update_best_dev_checkpoint"))
        model = torch.nn.Linear(2, 1)

        with tempfile.TemporaryDirectory() as temp_dir:
            best_wer, updated = train_cslt.update_best_dev_checkpoint(
                model=model,
                metrics={"wer": 40.0, "bleu_4": 30.0, "rouge_l": 60.0},
                best_wer=float("inf"),
                work_dir=Path(temp_dir),
                epoch_number=10,
            )
            self.assertTrue(updated)
            self.assertEqual(best_wer, 40.0)
            checkpoint_path = Path(temp_dir) / "best_model_by_dev_wer.pt"
            metadata_path = Path(temp_dir) / "best_dev_metrics.json"
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue(metadata_path.is_file())

            first_checkpoint = checkpoint_path.read_bytes()
            best_wer, updated = train_cslt.update_best_dev_checkpoint(
                model=model,
                metrics={"wer": 41.0, "bleu_4": 31.0, "rouge_l": 61.0},
                best_wer=best_wer,
                work_dir=Path(temp_dir),
                epoch_number=20,
            )
            self.assertFalse(updated)
            self.assertEqual(best_wer, 40.0)
            self.assertEqual(checkpoint_path.read_bytes(), first_checkpoint)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["epoch"], 10)
            self.assertEqual(metadata["wer"], 40.0)

    def test_dev_best_checkpoint_pairs_full_c2st_sidecar(self):
        model = torch.nn.Linear(2, 1)
        c2st_module = torch.nn.Linear(3, 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            train_cslt.update_best_dev_checkpoint(
                model=model,
                metrics={"wer": 35.0, "bleu_4": 1.0, "rouge_l": 2.0},
                best_wer=float("inf"),
                work_dir=Path(temp_dir),
                epoch_number=3,
                c2st_module=c2st_module,
            )

            sidecar_path = Path(temp_dir) / "best_c2st_by_dev_wer.pt"
            self.assertTrue(sidecar_path.is_file())
            saved = torch.load(
                sidecar_path,
                map_location="cpu",
                weights_only=True,
            )
            for key, value in c2st_module.state_dict().items():
                torch.testing.assert_close(value, saved[key])


class GeneralizationControlTest(unittest.TestCase):
    def test_optimizer_uses_discriminative_encoder_learning_rate(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 4)
                self.temporal_adapter = torch.nn.Linear(4, 5)
                self.ctc_head = torch.nn.Linear(5, 2)

        model = TinyModel()
        auxiliary = torch.nn.Linear(2, 2)
        optimizer, parameters = train_cslt.build_optimizer(
            model=model,
            auxiliary_parameters=auxiliary.parameters(),
            optimizer_name="adamw",
            lr=1e-4,
            encoder_lr_scale=0.1,
            weight_decay=1e-3,
        )

        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual(set(groups), {"encoder", "task"})
        self.assertAlmostEqual(groups["encoder"]["lr"], 1e-5)
        self.assertAlmostEqual(groups["task"]["lr"], 1e-4)
        self.assertAlmostEqual(groups["encoder"]["weight_decay"], 1e-3)
        self.assertAlmostEqual(groups["task"]["weight_decay"], 1e-3)
        self.assertEqual(len(parameters), len({id(parameter) for parameter in parameters}))
        self.assertEqual(
            {id(parameter) for parameter in parameters},
            {
                id(parameter)
                for parameter in list(model.parameters()) + list(auxiliary.parameters())
            },
        )

    def test_dev_wer_early_stopping_resets_only_on_meaningful_improvement(self):
        stopper = train_cslt.DevWEREarlyStopping(patience=2, min_delta=0.1)

        self.assertFalse(stopper.step(40.0))
        self.assertFalse(stopper.step(39.95))
        self.assertTrue(stopper.step(40.2))

        stopper = train_cslt.DevWEREarlyStopping(patience=2, min_delta=0.1)
        self.assertFalse(stopper.step(40.0))
        self.assertFalse(stopper.step(39.8))
        self.assertFalse(stopper.step(39.85))
        self.assertTrue(stopper.step(39.9))

    def test_dev_wer_early_stopping_observes_without_spending_patience(self):
        stopper = train_cslt.DevWEREarlyStopping(
            patience=2,
            min_delta=0.1,
            start_epoch=4,
        )

        self.assertFalse(stopper.step(40.0, epoch_number=1))
        self.assertFalse(stopper.step(39.8, epoch_number=2))
        self.assertFalse(stopper.step(40.0, epoch_number=3))
        self.assertEqual(stopper.best_wer, 39.8)
        self.assertEqual(stopper.bad_evaluations, 0)
        self.assertFalse(stopper.step(40.1, epoch_number=4))
        self.assertTrue(stopper.step(40.2, epoch_number=5))

    def test_cli_exposes_generalization_controls(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "src/student_model/train_cslt.py", "--help"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        for option in (
            "--optimizer",
            "--weight_decay",
            "--encoder_lr_scale",
            "--holistic77_split_lr",
            "--transferred_lr_scale",
            "--freeze_transferred",
            "--load_hand42_model_checkpoint",
            "--hand42_skeleton_dir",
            "--mphf_lite",
            "--mphf_lite_bottleneck",
            "--mphf_lite_part_dropout",
            "--lr_scheduler",
            "--lr_scheduler_factor",
            "--lr_scheduler_patience",
            "--min_lr",
            "--early_stopping_patience",
            "--early_stopping_min_delta",
            "--early_stopping_start_epoch",
            "--kd_warmup_epochs",
            "--kd_decay_start_epoch",
            "--kd_final_weight",
            "--spatial_augment_probability",
            "--spatial_augment_rotation_deg",
            "--spatial_augment_scale_min",
            "--spatial_augment_scale_max",
            "--spatial_augment_translation",
        ):
            self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
