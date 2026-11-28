import math
import unittest

import torch
import torch.nn as nn

from src.student_model.bn_recalibration import (
    average_state_dicts,
    extract_checkpoint_weights,
    parameter_state_sha256,
    recalibrate_batchnorm_stats,
)
from src.student_model.evaluation.ctc_decoder import (
    KneserNeyLanguageModel,
    build_train_gloss_lm,
    ctc_prefix_beam_decode,
)


class KneserNeyLanguageModelTest(unittest.TestCase):
    def test_exact_normalization_across_seen_and_unseen_contexts(self):
        sequences = [
            [4, 5, 6],
            [4, 5, 7],
            [4, 8, 6],
            [9, 5, 6, 10],
            [4, 5, 6],
        ]
        vocab_tokens = {4, 5, 6, 7, 8, 9, 10, 11}  # 11 is unseen OOV in vocab
        for order in (1, 2, 3):
            lm = KneserNeyLanguageModel.from_sequences(
                sequences,
                order=order,
                discount=0.75,
                vocab_tokens=vocab_tokens,
            )
            contexts = [
                (),
                (4,),
                (4, 5),
                (9, 11),      # unseen context
                (11, 11),     # completely unseen context
            ]
            all_targets = list(vocab_tokens) + [KneserNeyLanguageModel.EOS]
            for prefix in contexts:
                probs = [
                    math.exp(lm.end_log_prob(prefix))
                    if t == KneserNeyLanguageModel.EOS
                    else math.exp(lm.log_prob(prefix, t))
                    for t in all_targets
                ]
                self.assertTrue(all(p > 0.0 for p in probs))
                self.assertAlmostEqual(sum(probs), 1.0, places=6)

    def test_serialization_roundtrip_preserves_log_probs(self):
        lm = KneserNeyLanguageModel.from_sequences(
            [[4, 5, 6]] * 5 + [[4, 7, 8]] * 2,
            order=3,
            discount=0.7,
            vocab_tokens={4, 5, 6, 7, 8, 9},
        )
        restored = KneserNeyLanguageModel.from_dict(lm.to_dict())
        for prefix in [(), (4,), (4, 5), (9, 4)]:
            for tok in (4, 5, 6, 7, 8, 9):
                self.assertAlmostEqual(
                    lm.log_prob(prefix, tok),
                    restored.log_prob(prefix, tok),
                    places=9,
                )
            self.assertAlmostEqual(
                lm.end_log_prob(prefix),
                restored.end_log_prob(prefix),
                places=9,
            )

    def test_build_train_gloss_lm_strictly_ignores_dev_and_test(self):
        global_index = {
            "train_1": {"subset": "train", "gloss_ids": [4, 5, 6]},
            "train_2": {"subset": "train", "gloss_ids": [4, 5, 7]},
            "dev_leak": {"subset": "dev", "gloss_ids": [4, 5, 999]},
            "test_leak": {"subset": "test", "gloss_ids": [4, 5, 999]},
        }
        lm = build_train_gloss_lm(
            global_index,
            order=3,
            smoothing="kneser_ney",
            discount=0.75,
            vocab_tokens={4, 5, 6, 7, 999},
        )
        self.assertNotIn(999, lm.unigram_counts)
        self.assertGreater(lm.log_prob((4, 5), 6), lm.log_prob((4, 5), 999))

    def test_zero_weight_matches_pure_acoustic_and_positive_weight_disambiguates_trigram(self):
        # Frame 0: token 4; Frame 1: blank; Frame 2: token 5; Frame 3: blank; Frame 4: token 7 slightly > 6
        logits = torch.full((5, 10), -8.0)
        logits[0, 4] = 6.0
        logits[1, 0] = 6.0
        logits[2, 5] = 6.0
        logits[3, 0] = 6.0
        logits[4, 6] = 4.7
        logits[4, 7] = 5.0

        lm = KneserNeyLanguageModel.from_sequences(
            [[4, 5, 6]] * 25 + [[8, 5, 7]] * 25,  # bigram (5->6) == (5->7), only trigram (4,5->6) wins!
            order=3,
            discount=0.75,
            vocab_tokens={4, 5, 6, 7, 8},
        )
        pure = ctc_prefix_beam_decode(logits, blank_id=0, beam_width=6, token_top_k=6)
        zero_lm = ctc_prefix_beam_decode(
            logits, blank_id=0, beam_width=6, token_top_k=6,
            language_model=lm, lm_weight=0.0, word_bonus=0.0,
        )
        trigram_lm = ctc_prefix_beam_decode(
            logits, blank_id=0, beam_width=6, token_top_k=6,
            language_model=lm, lm_weight=1.0, word_bonus=0.0,
        )
        self.assertEqual(pure, [4, 5, 7])
        self.assertEqual(zero_lm, pure)
        self.assertEqual(trigram_lm, [4, 5, 6])


class BNRecalibrationAndSWATest(unittest.TestCase):
    def _make_dummy_model(self):
        class TinyBNStudent(nn.Module):
            supports_output_lengths = True

            def __init__(self):
                super().__init__()
                self.bn = nn.BatchNorm1d(3)
                self.drop = nn.Dropout(p=0.5)
                self.head = nn.Linear(3, 10)

            def forward(self, joints, bones, motion, output_lengths=None):
                # joints: [B, 3, T, 21, 2]
                x = joints.mean(dim=(-1, -2))  # [B, 3, T]
                x = self.bn(x)
                x = self.drop(x)
                x = x.permute(0, 2, 1)
                return {"ctc_logits": self.head(x)}

        return TinyBNStudent()

    def test_rejects_batch_size_greater_than_one_or_padded_frames(self):
        model = self._make_dummy_model()
        bad_bsz = [{
            "joints": torch.ones(2, 3, 8, 42, 1),
            "bones": torch.ones(2, 3, 8, 42, 1),
            "motion": torch.ones(2, 3, 8, 42, 1),
            "input_lengths": torch.tensor([8, 8]),
            "gloss_ids": torch.tensor([[4], [5]]),
            "gloss_lengths": torch.tensor([1, 1]),
        }]
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            recalibrate_batchnorm_stats(model, bad_bsz, torch.device("cpu"))

        bad_pad = [{
            "joints": torch.ones(1, 3, 8, 42, 1),
            "bones": torch.ones(1, 3, 8, 42, 1),
            "motion": torch.ones(1, 3, 8, 42, 1),
            "input_lengths": torch.tensor([6]),
            "gloss_ids": torch.tensor([[4]]),
            "gloss_lengths": torch.tensor([1]),
        }]
        with self.assertRaisesRegex(ValueError, "padded"):
            recalibrate_batchnorm_stats(model, bad_pad, torch.device("cpu"))

    def test_preserves_weights_restores_modes_and_computes_exact_clean_stats(self):
        model = self._make_dummy_model().eval()
        model.bn.momentum = 0.25
        sha_before = parameter_state_sha256(model)

        c1 = torch.full((1, 3, 8, 42, 1), 2.0)
        c2 = torch.full((1, 3, 12, 42, 1), 4.0)
        loader = [
            {
                "joints": c1, "bones": c1, "motion": c1,
                "input_lengths": torch.tensor([8]),
                "gloss_ids": torch.tensor([[4]]), "gloss_lengths": torch.tensor([1]),
            },
            {
                "joints": c2, "bones": c2, "motion": c2,
                "input_lengths": torch.tensor([12]),
                "gloss_ids": torch.tensor([[5]]), "gloss_lengths": torch.tensor([1]),
            },
        ]
        stats = recalibrate_batchnorm_stats(model, loader, torch.device("cpu"))
        self.assertEqual(stats["num_samples"], 2)
        self.assertEqual(parameter_state_sha256(model), sha_before)
        self.assertFalse(model.training)
        self.assertFalse(model.bn.training)
        self.assertEqual(model.bn.momentum, 0.25)
        torch.testing.assert_close(model.bn.running_mean, torch.full((3,), 3.0))

    def test_extract_and_average_state_dicts(self):
        payload = {
            "model_state_dict": {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor(5)},
            "ema_state_dict": {
                "decay": 0.999,
                "module_state_dict": {"w": torch.tensor([3.0, 4.0]), "n": torch.tensor(5)},
            },
        }
        ema_w = extract_checkpoint_weights(payload, prefer_ema=True)
        raw_w = extract_checkpoint_weights(payload, prefer_ema=False)
        torch.testing.assert_close(ema_w["w"], torch.tensor([3.0, 4.0]))
        torch.testing.assert_close(raw_w["w"], torch.tensor([1.0, 2.0]))
        avg = average_state_dicts([raw_w, ema_w])
        torch.testing.assert_close(avg["w"], torch.tensor([2.0, 3.0]))
        self.assertEqual(int(avg["n"].item()), 5)


if __name__ == "__main__":
    unittest.main()
