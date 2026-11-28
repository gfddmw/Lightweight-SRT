"""Invented lexical contract tests; these are not a semantic-accuracy benchmark."""
import json
import unittest
from pathlib import Path

try:
    from src.student_model.evaluation import sentence_semantics as semantics
except ImportError:
    semantics = None


class CriticalFactTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(semantics, "The critical-fact evaluator has not been implemented")

    def test_chinese_and_arabic_numbers(self):
        for text, expected in [
            ("我四岁", ["4"]), ("两百零三元", ["203"]),
            ("二〇二六年十月二十一日", ["10", "2026", "21"]),
            ("十二人", ["12"]), ("二十人", ["20"]),
            ("3.50元", ["3.5"]), ("三点五元", ["3.5"]),
            ("一点五元", ["1.5"]), ("负三度", ["-3"]),
            ("我要三支笔", ["3"]), ("答案是三。", ["3"]),
            ("十万人", ["100000"]), ("一亿零两万个人", ["100020000"]),
            ("一万一千元", ["11000"]),
            ("一千万不够", ["10000000"]),
        ]:
            with self.subTest(text=text):
                self.assertEqual(expected, semantics.extract_critical_facts(text)["numbers"])

    def test_lexical_one_and_non_numeric_words(self):
        self.assertEqual([], semantics.extract_critical_facts("一直看一看，一定不错，十一月花开。")['negation'])
        self.assertEqual(["11"], semantics.extract_critical_facts("一直看一看，一定不错，十一月花开。")['numbers'])

    def test_pronouns_use_longest_match_and_third_person_equivalence(self):
        facts = semantics.extract_critical_facts("我们、咱们、你们、您、她、他们，其他吉他")
        self.assertEqual(["first_plural", "second_plural", "second_singular", "third_plural", "third_singular"], facts['people'])

    def test_time_aliases_and_age_gloss_context(self):
        self.assertEqual(["tomorrow", "yesterday"], semantics.extract_critical_facts("明日和昨天")['time'])
        self.assertEqual(["this_year"], semantics.extract_critical_facts("今天 年龄 二十四 岁", gloss=True)['time'])
        self.assertEqual(["today"], semantics.extract_critical_facts("今天二十四岁")['time'])

    def test_negation_scope_and_lexical_exceptions(self):
        for text, expected in [("不 一直 上网", ["not_always"]),
                               ("不能一直上网", ["not_always"]),
                               ("并不是一直上网", ["not_always"]),
                               ("不能上网", ["negative"]),
                               ("一直不能上网", ["never"]),
                               ("还没有去", ["not_yet"]),
                               ("不一定去", ["not_necessarily"]),
                               ("没有必要去", ["no_need"]),
                               ("不得不去，风景不错，不仅漂亮", []),
                               ("特别漂亮，别人也喜欢，未来可期", [])]:
            self.assertEqual(expected, semantics.extract_critical_facts(text)['negation'])

    def test_time_phrase_paraphrase_is_preserved(self):
        self.assertEqual(semantics.extract_critical_facts("今晚出发"), semantics.extract_critical_facts("今天晚上出发"))

    def test_empty_hypothesis_after_abstention_is_a_failure(self):
        scores = semantics.score_critical_facts(["我四岁。"], [""])
        self.assertEqual(0.0, scores['critical_exact_rate'])
        self.assertEqual(2, scores['missing_count'])
        self.assertEqual(0.0, scores['numbers']['recall'])

    def test_shared_invented_cases(self):
        fixture = Path(__file__).resolve().parents[1] / "data/contracts/sentence-critical-cases.json"
        cases = json.loads(fixture.read_text(encoding="utf-8"))["cases"]
        for case in cases:
            with self.subTest(case=case['id']):
                self.assertEqual(case['expected'], semantics.validate_critical_meaning(
                    case['gloss'], case['sentence'], case.get('alternatives', [])))

    def test_scoring_counts_missing_and_hallucinated_facts(self):
        scores = semantics.score_critical_facts(["我四岁。", "学校漂亮。", "明天他不去。"],
                                               ["我五岁。", "学校美丽。", "昨天你去。"])
        self.assertEqual(3, scores['sample_count'])
        self.assertEqual(2, scores['critical_eligible_count'])
        self.assertEqual(0, scores['critical_exact_count'])
        self.assertEqual(0.0, scores['critical_exact_rate'])
        self.assertEqual(4, scores['missing_count'])
        self.assertEqual(3, scores['hallucinated_count'])
        self.assertEqual(0.5, scores['people']['precision'])
        self.assertEqual(0.5, scores['people']['recall'])
        self.assertEqual(2, scores['people']['eligible_sample_count'])

    def test_no_critical_facts_is_not_perfect_semantic_accuracy(self):
        scores = semantics.score_critical_facts(["学校漂亮。"], ["学校关闭。"])
        self.assertIsNone(scores['critical_exact_rate'])
        self.assertIsNone(scores['numbers']['f1'])
        self.assertEqual(0, scores['critical_eligible_count'])

    def test_added_critical_fact_is_eligible(self):
        scores = semantics.score_critical_facts(["去公园。"], ["明天去公园。"])
        self.assertEqual(1, scores['critical_eligible_count'])
        self.assertEqual(1, scores['hallucinated_count'])
        self.assertEqual(0.0, scores['time']['precision'])
        self.assertIsNone(scores['time']['recall'])

    def test_mismatched_input_lengths_fail(self):
        with self.assertRaises(ValueError):
            semantics.score_critical_facts(["我去"], [])

    def test_invalid_candidate_weight_is_ignored(self):
        self.assertIsNone(semantics.validate_critical_meaning("我4岁", "我四岁", [("我5岁", float('nan'))]))

    def test_clear_roles_bind_actor_predicate_and_object(self):
        self.assertEqual(["first_singular|like|second_singular"],
                         semantics.extract_critical_facts("我很喜欢你。")['roles'])
        self.assertEqual(["second_singular|help|first_singular"],
                         semantics.extract_critical_facts("您一直帮助我。")['roles'])
        self.assertEqual(["first_singular|hate|second_singular"],
                         semantics.extract_critical_facts("我非常厌恶你。")['roles'])

    def test_unclear_roles_are_unknown_not_inferred(self):
        for text in ["你 我 喜欢", "我被你喜欢", "小王喜欢你", "我喜欢你的书", "我希望你帮助我"]:
            with self.subTest(text=text):
                self.assertEqual([], semantics.extract_critical_facts(text)['roles'])

    def test_role_scoring_exposes_limited_coverage_and_counts_abstentions(self):
        scores = semantics.score_critical_facts(
            ["我喜欢你", "你帮助我", "学校漂亮", "你 我 喜欢"],
            ["你喜欢我", "", "学校美丽", "我喜欢你"])
        roles = scores['roles']
        self.assertEqual(2, roles['reference_count'])
        self.assertEqual(2, roles['hypothesis_count'])
        self.assertEqual(0, roles['true_positive_count'])
        self.assertEqual(3, roles['eligible_sample_count'])
        self.assertEqual(2, roles['reference_eligible_sample_count'])
        self.assertEqual(2, roles['hypothesis_eligible_sample_count'])
        self.assertEqual(1, roles['comparable_sample_count'])
        self.assertEqual(0.75, roles['coverage_rate'])
        self.assertEqual(0.25, roles['comparable_rate'])
        self.assertEqual(2, roles['missing_count'])
        self.assertEqual(2, roles['hallucinated_count'])


if __name__ == '__main__':
    unittest.main()
