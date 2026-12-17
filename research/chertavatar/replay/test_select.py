"""Run on CPU under the offline renderer interpreter."""

import unittest

import torch
from phase1_select import mix


class MixTest(unittest.TestCase):
    def test_mask_and_norm(self):
        gen = torch.Generator().manual_seed(7)
        for dtype in (torch.float32, torch.bfloat16):
            base = torch.randn((1, 8, 4, 12, 16), generator=gen, dtype=dtype)
            seen = base + 0.05 * torch.randn(base.shape, generator=gen, dtype=dtype)
            mask = torch.zeros(12, 16)
            mask[6, 7] = 1
            mask[6, 8] = 0.5
            x, ratio, _ = mix(base, seen, mask, "selective")
            self.assertTrue(torch.equal(x[..., 6, 7], seen[..., 6, 7]))
            self.assertTrue(torch.equal(x[..., :6, :], base[..., :6, :]))
            self.assertGreater(ratio, 0)
            self.assertLess(ratio, 1)
            uniform, _, err = mix(base, seen, mask, "uniform")
            self.assertLess(err, 0.02)
            self.assertAlmostEqual(
                (
                    (uniform.float() - base.float()).norm()
                    / (x.float() - base.float()).norm()
                ).item(),
                1,
                delta=0.02,
            )
            self.assertTrue(torch.equal(mix(base, seen, mask, "restore")[0], base))

    def test_many_bf16_ties(self):
        base = torch.ones((1, 8, 4, 12, 16), dtype=torch.bfloat16)
        mask = torch.zeros(12, 16)
        mask[5, 4:9] = 1
        trial, _, err = mix(base, base + 0.0625, mask, "uniform")
        self.assertLess(err, 0.02)
        self.assertGreater(trial.float().std().item(), 0)
        self.assertGreater(trial.min().item(), 1.0)

    def test_zero(self):
        x = torch.zeros(1, 4, 4, 12, 16)
        for kind in ("selective", "restore", "uniform"):
            self.assertTrue(torch.equal(mix(x, x, x[0, 0, 0], kind)[0], x))
        with self.assertRaises(ValueError):
            mix(x, x, x[0, 0, 0], "bad")


if __name__ == "__main__":
    unittest.main()
