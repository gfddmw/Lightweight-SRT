import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
from src.common import sentence_training_data as data


class SentenceTrainingDataTest(unittest.TestCase):
    def test_plain_source_is_explicit_and_keeps_primary_without_unused_boundaries(self):
        self.assertEqual(data.format_source('我  明天 去 学校', source_format='plain'), '手语译文：我 明天 去 学校')
        tokenizer = data.load_tokenizer(ROOT / 'pretrained/chinese_t5_small_17b1480')
        ids = data.encode_source('我 明天 去 学校', [], tokenizer, 128, source_format='plain')
        self.assertEqual(ids, tokenizer.encode('手语译文：我 明天 去 学校'))
        self.assertNotIn(1, ids)
        with self.assertRaises(ValueError):
            data.format_source('我 去', source_format='unknown')

    def test_plain_optional_evidence_retains_candidate_separator_and_bounds(self):
        tokenizer = data.load_tokenizer(ROOT / 'pretrained/chinese_t5_small_17b1480')
        choices = [{'gloss':'我 去', 'relative_weight':.8}, {'gloss':'你 来', 'relative_weight':.2}]
        text = data.format_source('我 去', choices, source_format='plain')
        self.assertIn('[unused2]', text)
        self.assertNotIn('[unused1]', text)
        ids=data.encode_source('我 去', choices, tokenizer, 128, source_format='plain')
        self.assertIn(2, ids)
        with self.assertRaises(ValueError):
            data.encode_source('我 '*200, [], tokenizer, 20, source_format='plain')

    def test_critical_target_tokens_receive_weight_without_weighting_padding(self):
        weights = data.token_loss_weights(["我", "不", "4", "明", "天", "椅", "[SEP]", "[PAD]"])
        self.assertTrue(all(weights[i] > weights[5] for i in [0, 1, 2, 3]))
        self.assertEqual(weights[-1], 0)
        self.assertEqual(weights[-2], 1)

    def test_only_training_records_can_be_added_as_noise(self):
        annotations = {"a": {"split": "train", "gloss": "我 去", "char": "我 去 。"},
                       "b": {"split": "test", "gloss": "他 来", "char": "他 来 。"}}
        with self.assertRaises(ValueError):
            data.training_examples(annotations, [{"sample_id": "b", "predicted_gloss": "你 来"}])

    def test_representative_clean_pairs_are_deduplicated_and_noisy_targets_verified(self):
        annotations = {"a": {"split": "train", "gloss": "我 去", "char": "我 去 。"},
                       "b": {"split": "train", "gloss": "我 去", "char": "我 去 。"},
                       "c": {"split": "dev", "gloss": "你 来", "char": "你 来 。"}}
        rows = data.training_examples(annotations, [{"sample_id": "b", "predicted_gloss": "我 来", "reference_text": "我去。"}])
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["kind"] for r in rows}, {"clean", "recognized"})
        self.assertTrue(all(r["target"] == "我去。" for r in rows))
        with self.assertRaises(ValueError):
            data.training_examples(annotations, [{"sample_id": "a", "predicted_gloss": "我 来", "reference_text": "别的答案"}])

    def test_source_format_preserves_boundaries_candidates_and_score_class(self):
        self.assertEqual(data.format_source("我 学校 去"), "手语译文：我 [unused1] 学校 [unused1] 去")
        candidates = [{"gloss": "我 学校 去", "relative_weight": .8}, {"gloss": "我 工作 去", "relative_weight": .2}]
        self.assertEqual(data.format_source("我 学校 去", candidates),
                         "手语译文：我 [unused1] 学校 [unused1] 去 [unused2] 我 [unused1] 工作 [unused1] 去 [unused3]")

    def test_target_contains_eos_without_duplicate_cls_and_long_primary_is_rejected(self):
        tokenizer = data.load_tokenizer(ROOT / "pretrained/chinese_t5_small_17b1480")
        ids = data.encode_target("我四岁。", tokenizer)
        self.assertEqual(ids[-1], 102)
        self.assertNotIn(101, ids)
        self.assertNotIn(0, ids)
        self.assertEqual(tokenizer.convert_tokens_to_ids("[unused1]"), 1)
        source = data.encode_source("我 去", [], tokenizer, 128)
        self.assertIn(1, source)
        self.assertEqual(source[0], 101)
        with self.assertRaises(ValueError):
            data.encode_source("我 " * 140, [], tokenizer, 128)

    def test_optional_alternatives_are_removed_before_primary_is_lost(self):
        tokenizer = data.load_tokenizer(ROOT / "pretrained/chinese_t5_small_17b1480")
        primary = "我 学校 去"
        candidates = [{"gloss": primary, "relative_weight": .7}, {"gloss": "你 " * 100, "relative_weight": .3}]
        ids = data.encode_source(primary, candidates, tokenizer, 24)
        self.assertLessEqual(len(ids), 24)
        self.assertIn(tokenizer.convert_tokens_to_ids("校"), ids)
        self.assertNotIn(tokenizer.convert_tokens_to_ids("你"), ids)


if __name__ == "__main__":
    unittest.main()
