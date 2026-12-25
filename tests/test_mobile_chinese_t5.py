from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".tools/sentence-training-libs"))
import torch
from transformers import T5Config, T5ForConditionalGeneration
from src.student_model.architecture.mobile_chinese_t5 import MobileChineseT5


class MobileChineseT5Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(21)
        config = T5Config(vocab_size=160, d_model=32, d_kv=8, d_ff=48, num_layers=2,
                          num_decoder_layers=2, num_heads=4, dropout_rate=0.,
                          decoder_start_token_id=101, eos_token_id=102, pad_token_id=0)
        self.reference = T5ForConditionalGeneration(config).eval()
        self.mobile = MobileChineseT5(dict(config.to_dict(), max_target_tokens=12, suppressed_token_ids=[0,100,101,103])).eval()
        self.mobile.load_hf_state(self.reference.state_dict())

    def test_encoder_relative_positions_and_padding_match_huggingface(self):
        for source in [torch.tensor([[101,5,6,102]]), torch.tensor([[101,8,102,0,0]]), torch.arange(4,45).unsqueeze(0)]:
            with torch.inference_mode():
                expected = self.reference.encoder(input_ids=source, attention_mask=source.ne(0)).last_hidden_state
                actual = self.mobile.encode(source)
            self.assertTrue(torch.allclose(expected, actual, atol=2e-5, rtol=2e-5), float((expected-actual).abs().max()))

    def test_cached_decoder_matches_full_prefix_logits(self):
        source = torch.tensor([[101,7,8,9,102]])
        for prefix in [torch.tensor([[101]]), torch.tensor([[101,11,12,13,14]]), torch.tensor([[101]+list(range(104,127))])]:
            with torch.inference_mode():
                expected = self.reference(input_ids=source, attention_mask=source.ne(0), decoder_input_ids=prefix, use_cache=False).logits
                actual = self.mobile.forward_logits(source, prefix)
            self.assertTrue(torch.allclose(expected, actual, atol=3e-5, rtol=3e-5), float((expected-actual).abs().max()))

    def test_scripted_bounded_generation_matches_reference_and_eager(self):
        source = torch.tensor([[101,7,8,102]])
        with torch.inference_mode():
            expected = self.reference.generate(input_ids=source, attention_mask=source.ne(0), max_new_tokens=12,
                                               suppress_tokens=[0,100,101,103], do_sample=False)[:,1:]
            actual = self.mobile(source)
            self.assertTrue(torch.equal(expected, actual))
            if hasattr(torch.jit, "script"):
                scripted = torch.jit.script(self.mobile)
                self.assertTrue(torch.equal(actual, scripted(source)))
            self.assertLessEqual(actual.size(1), 12)

    def test_cached_beam_search_scripts_and_trims_finished_sequence(self):
        source = torch.tensor([[101,7,8,102]])
        self.mobile.beam_width = 4
        with torch.inference_mode():
            actual = self.mobile(source)
            if hasattr(torch.jit, "script"):
                scripted = torch.jit.script(self.mobile)
                self.assertTrue(torch.equal(actual, scripted(source)))
            self.assertEqual(actual.size(0), 1)
            self.assertLessEqual(actual.size(1), 12)
            if 102 in actual[0].tolist():
                self.assertEqual(actual[0].tolist().index(102), actual.size(1)-1)

    def test_beam_recovers_a_complete_branch_that_greedy_misses(self):
        self.mobile.max_target_tokens = 2
        self.mobile.beam_width = 4
        def step(previous, mask, keys, values, cross_keys, cross_values, position):
            logits = torch.full((previous.size(0), 160), -20.)
            for i, token in enumerate(previous.tolist()):
                if token == 101:
                    logits[i,105], logits[i,106] = -.510826, -.916291
                elif token == 105:
                    logits[i,107], logits[i,102] = -.105361, -2.302585
                else:
                    logits[i,102], logits[i,107] = -.105361, -2.302585
            return logits, keys, values
        with patch.object(self.mobile, "step", side_effect=step):
            self.assertEqual(self.mobile(torch.tensor([[101,7,102]])).tolist(), [[106,102]])


if __name__ == "__main__":
    unittest.main()
