import unittest

import torch

from src.student_model.evaluation import ctc_decoder


class NGramLanguageModelTest(unittest.TestCase):
    def test_frequent_bigram_receives_higher_probability(self):
        language_model = ctc_decoder.NGramLanguageModel.from_sequences(
            [[1, 2]] * 10 + [[1, 3]],
            order=2,
            alpha=0.1,
        )

        self.assertGreater(
            language_model.log_prob((1,), 2),
            language_model.log_prob((1,), 3),
        )


class PrefixBeamDecoderTest(unittest.TestCase):
    def test_nbest_is_unique_score_sorted_and_preserves_top1(self):
        logits = torch.tensor(
            [
                [-0.5, 2.5, 2.0],
                [2.0, 1.5, 1.4],
                [1.0, 2.1, 2.0],
            ]
        )

        nbest = ctc_decoder.ctc_prefix_beam_nbest_decode(
            logits,
            blank_id=0,
            beam_width=8,
            nbest_size=4,
            token_top_k=3,
        )
        top1 = ctc_decoder.ctc_prefix_beam_decode(
            logits,
            blank_id=0,
            beam_width=8,
            token_top_k=3,
        )

        hypotheses = [tuple(item["tokens"]) for item in nbest]
        self.assertEqual(nbest[0]["tokens"], top1)
        self.assertEqual(len(hypotheses), len(set(hypotheses)))
        self.assertGreaterEqual(len(nbest), 2)
        self.assertTrue(
            all(
                nbest[index]["score"] >= nbest[index + 1]["score"]
                for index in range(len(nbest) - 1)
            )
        )

    def test_nbest_size_cannot_exceed_beam_width(self):
        with self.assertRaisesRegex(ValueError, "nbest_size"):
            ctc_decoder.ctc_prefix_beam_nbest_decode(
                torch.zeros(2, 3),
                blank_id=0,
                beam_width=2,
                nbest_size=3,
            )

    def test_language_model_can_resolve_acoustic_ambiguity(self):
        logits = torch.tensor(
            [
                [-3.0, 5.0, -3.0, -3.0],
                [-3.0, -3.0, 4.5, 5.0],
                [5.0, -3.0, -3.0, -3.0],
            ]
        )
        language_model = ctc_decoder.NGramLanguageModel.from_sequences(
            [[1, 2]] * 20 + [[1, 3]],
            order=2,
            alpha=0.1,
        )

        acoustic_only = ctc_decoder.ctc_prefix_beam_decode(
            logits,
            blank_id=0,
            beam_width=5,
            token_top_k=4,
        )
        language_aware = ctc_decoder.ctc_prefix_beam_decode(
            logits,
            blank_id=0,
            beam_width=5,
            token_top_k=4,
            language_model=language_model,
            lm_weight=2.0,
        )

        self.assertEqual(acoustic_only, [1, 3])
        self.assertEqual(language_aware, [1, 2])

    def test_disallowed_special_tokens_are_not_emitted(self):
        logits = torch.tensor(
            [
                [-3.0, 4.0, -3.0, 8.0],
                [5.0, -3.0, -3.0, -3.0],
            ]
        )

        decoded = ctc_decoder.ctc_prefix_beam_decode(
            logits,
            blank_id=0,
            beam_width=3,
            token_top_k=4,
            allowed_token_ids={1, 2},
        )

        self.assertEqual(decoded, [1])


if __name__ == "__main__":
    unittest.main()
