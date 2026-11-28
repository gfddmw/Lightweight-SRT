import unittest
from unittest.mock import patch

import torch

from src.student_model.architecture.gloss_sentence_model import (
    GlossSentenceModel, SentenceVocabulary, prepare_sentence_pairs,
    ScriptedSentenceGenerator,
)


class GlossSentenceModelTest(unittest.TestCase):
    def test_beam_can_recover_a_complete_sequence_that_greedy_misses(self):
        model = GlossSentenceModel(12, 12, 16, 24, 0).eval()
        source = torch.tensor([[5, 2]])

        def branching_step(previous, hidden, memory, keys, mask, source):
            logits = torch.full((previous.size(0), 12), -20.0)
            for i, token in enumerate(previous.tolist()):
                if token == 1:
                    logits[i, 5], logits[i, 6] = -0.510826, -0.916291
                elif token == 5:
                    logits[i, 7], logits[i, 2] = -0.105361, -2.302585
                else:
                    logits[i, 2], logits[i, 7] = -0.105361, -2.302585
            return logits, hidden

        with patch.object(model, "step", side_effect=branching_step):
            self.assertEqual(model.generate(source, 2).tolist(), [[5, 7]])
            self.assertEqual(model.generate_beam(source, 2, 4).tolist(), [[6, 2]])

    def test_character_copy_model_shares_training_only_vocabulary(self):
        data = {"a": {"split": "train", "gloss": "我 学校 去", "char": "我 去 学 校 。"},
                "b": {"split": "test", "gloss": "稀", "char": "罕"}}
        source, target, pairs = prepare_sentence_pairs(data, source_characters=True)
        self.assertEqual(source.tokens, target.tokens)
        self.assertEqual(source.tokens[4], "<sep>")
        self.assertNotIn("罕", target.tokens)
        self.assertNotIn("稀", source.tokens)
        self.assertEqual(source.encode_gloss("我 学校")[-1], 2)
        self.assertIn(4, source.encode_gloss("我 学校"))
        model = GlossSentenceModel(len(source.tokens), len(target.tokens), 16, 24, 0, copy_attention=True).eval()
        x = torch.tensor([pairs["train"][0]["source_ids"]])
        y = torch.tensor([pairs["train"][0]["target_ids"][:-1]])
        self.assertTrue(torch.isfinite(model(x, y)).all())
        s = torch.jit.script(ScriptedSentenceGenerator(model, 8))
        self.assertTrue(torch.equal(s(x), model.generate(x, 8)))

    def test_mobile_wrapper_scripts_and_preserves_tokens(self):
        torch.manual_seed(11)
        model = ScriptedSentenceGenerator(GlossSentenceModel(12, 14, 16, 24, 0).eval(), 8)
        source = torch.tensor([[4, 5, 2]])
        scripted = torch.jit.script(model)
        self.assertTrue(torch.equal(model(source), scripted(source)))

    def test_mobile_dense_encoder_matches_unpadded_training_encoder(self):
        torch.manual_seed(19)
        model = GlossSentenceModel(12, 12, 16, 24, 0, copy_attention=True).eval()
        for ids in [[5, 4, 6, 2], [3, 2], [5] * 80 + [2]]:
            source = torch.tensor([ids])
            model.mobile_compatible = False
            expected = model.generate(source, 12)
            model.mobile_compatible = True
            mobile = torch.jit.freeze(torch.jit.script(ScriptedSentenceGenerator(model, 12).eval()))
            self.assertTrue(torch.equal(expected, mobile(source)))

    def test_beam_search_is_bounded_scriptable_and_width_one_matches_greedy(self):
        torch.manual_seed(21)
        model = GlossSentenceModel(12, 12, 16, 24, 0, copy_attention=True).eval()
        model.mobile_compatible = True
        source = torch.tensor([[5, 4, 6, 2]])
        self.assertTrue(torch.equal(model.generate(source, 8), model.generate_beam(source, 8, 1)))
        scripted = torch.jit.script(ScriptedSentenceGenerator(model, 8, beam_width=4).eval())
        expected = model.generate_beam(source, 8, 4)
        self.assertTrue(torch.equal(expected, scripted(source)))
        self.assertEqual(expected.shape[0], 1)
        self.assertLessEqual(expected.shape[1], 8)
        self.assertFalse(any(i in [0, 1, 3, 4] for i in expected[0].tolist()))
        if 2 in expected[0].tolist():
            self.assertEqual(expected[0].tolist().index(2), expected.shape[1] - 1)

    def test_training_pairs_do_not_use_dev_or_test_targets_for_vocabulary(self):
        data = {
            "train": {"split": "train", "gloss": "我 学校 去", "char": "我 去 学 校 。"},
            "dev": {"split": "dev", "gloss": "甲", "char": "稀 有 字"},
            "test": {"split": "test", "gloss": "乙", "char": "测 试"},
        }
        source, target, pairs = prepare_sentence_pairs(data)
        self.assertEqual(len(pairs["train"]), 1)
        self.assertNotIn("稀", target.tokens)
        self.assertNotIn("测", target.tokens)
        self.assertNotIn("甲", source.tokens)
        self.assertEqual(pairs["train"][0]["text"], "我去学校。")

    def test_vocabulary_preserves_gloss_boundaries_and_special_tokens(self):
        vocab = SentenceVocabulary(["我", "学校", "去"])
        self.assertEqual(vocab.encode_gloss(" 我  学校 去 "), [4, 5, 6, 2])
        self.assertEqual(vocab.encode_gloss("未知"), [3, 2])
        self.assertEqual(vocab.encode_gloss("我 学校 去", max_tokens=3), [4, 5, 2])
        self.assertEqual(vocab.decode_characters([1, 4, 5, 2, 6]), "我学校")

    def test_model_shapes_masked_padding_and_bounded_generation(self):
        torch.manual_seed(7)
        model = GlossSentenceModel(12, 14, embedding_dim=16, hidden_dim=24, dropout=0).eval()
        source = torch.tensor([[4, 5, 2, 0], [6, 2, 0, 0]])
        target = torch.tensor([[1, 7, 8], [1, 9, 0]])
        logits = model(source, target)
        self.assertEqual(tuple(logits.shape), (2, 3, 14))
        self.assertTrue(torch.isfinite(logits).all())
        generated = model.generate(source, 5)
        self.assertEqual(generated.shape[0], 2)
        self.assertLessEqual(generated.shape[1], 5)
        self.assertTrue(torch.equal(generated, model.generate(source, 5)))
        a = model.generate(torch.tensor([[4, 5, 2]]), 5)
        b = model.generate(torch.tensor([[4, 5, 2, 0, 0, 0]]), 5)
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
