import unittest
import numpy as np
from export import PROTECTED, quantize_g32, target_format

class ExpertPackingTest(unittest.TestCase):
    def test_signed_codes_and_per_group_scale(self):
        levels = np.array([0, 7, -7, -1, 5, -6, 3, 2] * 4, dtype=np.float32)
        source = np.stack((levels, levels * 0.125, levels * 0))
        packed = quantize_g32(source)
        self.assertEqual(packed.shape, (3, 18))
        scales = packed[:, :2].copy().view("<f2").astype(np.float32)
        nibbles = np.empty((3, 32), dtype=np.int8)
        codes = packed[:, 2:]
        nibbles[:, ::2] = codes & 15
        nibbles[:, 1::2] = codes >> 4
        nibbles[nibbles > 7] -= 16
        np.testing.assert_array_equal(scales * nibbles, source)


class TargetPrecisionTest(unittest.TestCase):
    def test_dense_expert_and_state_formats(self):
        for layer in range(40):
            expected = "fp16" if layer in PROTECTED else "w4g32"
            for field, shape in (("mlp.experts.down_proj", [256, 2048, 512]),
                                 ("linear_attn.in_proj_qkv.weight", [8192, 2048]),
                                 ("mlp.shared_expert_gate.weight", [1, 2048])):
                self.assertEqual(target_format(f"layers.{layer}.{field}", shape, "BF16"), expected)
            for field, shape in (("linear_attn.norm.weight", [128]), ("linear_attn.conv1d.weight", [8192, 1, 4])):
                self.assertEqual(target_format(f"layers.{layer}.{field}", shape, "BF16"), "fp16")
        for name, expected in (("lm_head.weight", "w4g32"), ("draft.lm_head.weight", "fp16"),
                               ("embed_tokens.weight", "fp16"), ("draft.fc.weight", "fp16")):
            self.assertEqual(target_format(name, [248320, 2048], "BF16"), expected)
