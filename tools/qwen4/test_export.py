import unittest
import numpy as np
from export import quantize_g32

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
