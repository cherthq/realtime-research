import unittest

import torch
from auto_anchor import SCALES, center


class TestAnchor(unittest.TestCase):
    def test_only_history(self):
        x = torch.randn(1, 128, 4, 12, 16)
        m = torch.zeros(1, 1, 1, 12, 16)
        m[..., 6, 7] = 1
        for mode in SCALES:
            y = x.clone()
            out = center(y, x + 1, m, mode)
            self.assertTrue(torch.equal(x, y))
            diff = out - x
            self.assertLessEqual(diff.abs().max(), 0.031251)
            self.assertLess((diff[:, :, 1:] - diff[:, :, :1]).abs().max(), 1.0e-6)
            self.assertEqual(diff[..., 6, 7].abs().sum(), 0)
            self.assertGreater(diff[..., 11, 15].mean(), 0)
            if mode in ("outer", "soft", "still"):
                self.assertEqual(diff[..., 1:9, 4:11].abs().sum(), 0)
            self.assertTrue(torch.equal(center(x, x, m, mode), x))


if __name__ == "__main__":
    unittest.main()
