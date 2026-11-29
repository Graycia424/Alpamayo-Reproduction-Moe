"""Regression checks for prefill positions and masks shared by R1 training stages."""

import unittest

import torch

from trajectory_moe.training.train_decoder_expert import expert_attention_inputs


class PrefillAttentionTest(unittest.TestCase):
    def test_right_padding_and_per_sample_rope_offsets(self):
        prefix = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
        positions, mask = expert_attention_inputs(prefix, torch.tensor([[-2], [-1]]), 2, torch.float32)
        expected_positions = torch.tensor([[2, 3], [3, 4]]).expand(3, -1, -1)
        torch.testing.assert_close(positions, expected_positions)

        expected_mask = torch.zeros(2, 1, 2, 6)
        expected_mask[0, :, :, 2:4] = torch.finfo(torch.float32).min
        torch.testing.assert_close(mask, expected_mask)

    def test_dense_prefix_without_rope_offsets(self):
        positions, mask = expert_attention_inputs(torch.ones(1, 4), None, 2, torch.bfloat16)
        torch.testing.assert_close(positions, torch.tensor([4, 5]).expand(3, 1, -1))
        torch.testing.assert_close(mask, torch.zeros(1, 1, 2, 6, dtype=torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
