import unittest

from scripts.evaluation.run_local_sentence_evaluation import (
    make_request_body,
    normalize_sentence,
    parse_sentence_response,
    summarize_sentences,
)


class LocalSentenceEvaluationTest(unittest.TestCase):
    def test_normalization_ignores_spacing_and_punctuation_but_preserves_negation(self):
        self.assertEqual(normalize_sentence("他 今 年 四 岁 。"), "他今年四岁")
        self.assertNotEqual(normalize_sentence("我不去学校。"), normalize_sentence("我去学校。"))

    def test_reference_sentences_are_never_part_of_the_model_request(self):
        body = make_request_body("我 学校 去", "test-model", "system-instruction")
        self.assertEqual(body["messages"][1]["role"], "user")
        import json
        data = json.loads(body["messages"][1]["content"])
        self.assertEqual(data, {"gloss": "我 学校 去", "previous_sentences": []})
        self.assertEqual(body["temperature"], 0.1)
        self.assertEqual(body["max_tokens"], 512)

    def test_response_validation_matches_android_final_sentence_rules(self):
        self.assertEqual(parse_sentence_response({"choices": [{"finish_reason": "stop", "message": {"content": "我明天去学校"}}]}), "我明天去学校。")
        for reason, text in [("length", "我明天"), ("stop", "我 明天 学校 去"), ("stop", "")]:
            with self.assertRaises(ValueError):
                parse_sentence_response({"choices": [{"finish_reason": reason, "message": {"content": text}}]})

    def test_failed_calls_remain_in_the_overall_accuracy_denominator(self):
        rows = [
            {"reference_text": "他今年四岁。", "sentence": "他 今年 四岁！", "status": "success"},
            {"reference_text": "我不去学校。", "sentence": "我去学校。", "status": "success"},
            {"reference_text": "你好。", "sentence": "", "status": "http_429"},
        ]
        summary = summarize_sentences(rows)
        self.assertEqual(summary["total_samples"], 3)
        self.assertEqual(summary["successful_samples"], 2)
        self.assertEqual(summary["exact_sentences"], 1)
        self.assertAlmostEqual(summary["overall_exact_sentence_accuracy"], 1 / 3)
        self.assertAlmostEqual(summary["successful_exact_sentence_accuracy"], 0.5)
        self.assertEqual(summary["failed_samples"], 1)

    def test_perfect_predictions_have_zero_character_error(self):
        summary = summarize_sentences([
            {"reference_text": "我明天要去学校。", "sentence": "我明天要去学校。", "status": "success"},
        ])
        self.assertEqual(summary["character_error_rate"], 0)
        self.assertAlmostEqual(summary["character_bleu4"], 100)
        self.assertAlmostEqual(summary["character_rouge_l"], 100)


if __name__ == "__main__":
    unittest.main()
