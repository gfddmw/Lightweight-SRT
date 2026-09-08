import unittest

import torch

from src.student_model.architecture.c2st_lite import (
    C2STLiteDecoder,
    masked_sequence_cross_entropy,
)


class C2STLiteDecoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.decoder = C2STLiteDecoder(
            visual_dim=8,
            num_classes=5,
            d_model=8,
            nhead=2,
            num_layers=2,
            dim_feedforward=16,
            dropout=0.0,
            max_target_length=6,
        )

    def test_shifted_inputs_use_dedicated_bos_and_length_mask(self):
        gloss_ids = torch.tensor([[0, 2, 4], [3, 0, 0]])
        gloss_lengths = torch.tensor([3, 1])

        decoder_ids = self.decoder.build_decoder_inputs(
            gloss_ids,
            gloss_lengths,
        )

        self.assertEqual(self.decoder.bos_id, 5)
        self.assertEqual(self.decoder.pad_id, 6)
        self.assertTrue(
            torch.equal(
                decoder_ids,
                torch.tensor([[5, 0, 2], [5, 6, 6]]),
            )
        )

    def test_forward_shape_and_gradients_reach_visual_context(self):
        visual_features = torch.randn(2, 4, 8, requires_grad=True)
        gloss_ids = torch.tensor([[0, 2, 4], [3, 0, 0]])
        gloss_lengths = torch.tensor([3, 1])

        logits = self.decoder(
            visual_features=visual_features,
            visual_lengths=torch.tensor([4, 2]),
            gloss_ids=gloss_ids,
            gloss_lengths=gloss_lengths,
        )
        loss = masked_sequence_cross_entropy(
            logits,
            gloss_ids,
            gloss_lengths,
        )
        loss.backward()

        self.assertEqual(logits.shape, (2, 3, 5))
        self.assertIsNotNone(visual_features.grad)
        self.assertGreater(visual_features.grad.abs().sum().item(), 0.0)

    def test_padding_target_values_do_not_change_loss(self):
        logits = torch.randn(2, 3, 5)
        original = torch.tensor([[0, 2, 4], [3, 0, 0]])
        changed_padding = original.clone()
        changed_padding[1, 1:] = torch.tensor([4, 2])
        lengths = torch.tensor([3, 1])

        first = masked_sequence_cross_entropy(logits, original, lengths)
        second = masked_sequence_cross_entropy(
            logits,
            changed_padding,
            lengths,
        )

        torch.testing.assert_close(first, second)

    def test_float16_logits_use_stable_float32_cross_entropy(self):
        logits = torch.randn(
            2,
            3,
            5,
            dtype=torch.float16,
            requires_grad=True,
        )
        targets = torch.tensor([[0, 2, 4], [3, 0, 0]])

        loss = masked_sequence_cross_entropy(
            logits,
            targets,
            torch.tensor([3, 1]),
        )
        loss.backward()

        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
