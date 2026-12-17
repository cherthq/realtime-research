from importlib.util import find_spec
import unittest

import numpy as np

from phase45 import motion


class Pose(unittest.TestCase):
    def test_dc_and_band(self):
        rng = np.random.default_rng(420)
        field = rng.normal(size=(8, 3, 12, 16))
        a = field[:4].mean(0)
        weight = rng.random(size=(12, 16))
        for name in ["anchor", "swing"]:
            x = motion.posture(field, a, weight, name)
            np.testing.assert_allclose((x * weight).sum((-2, -1)), 0, atol=1e-11)
            np.testing.assert_allclose(
                motion.posture(field + 2.0, a, weight, name), x, atol=1e-12
            )
            if name == "swing":
                np.testing.assert_allclose(x[1::2], x[::2], atol=1e-12)
            np.testing.assert_allclose(
                x[:6], motion.posture(field[:6], a, weight, name)
            )
            with self.assertRaises(ValueError):
                motion.posture(field, None, weight, name)

    @unittest.skipUnless(find_spec("torch"), "GPU capture process provides PyTorch")
    def test_support(self):
        import torch

        z = torch.randn(1, 128, 8, 12, 16, dtype=torch.bfloat16)
        future = z.clone()
        future[:, :, 6:] += 15
        w = torch.ones(12, 16)
        w[:7] = 0
        for arm in ("anchor20", "anchor40", "swing20", "swing40"):
            a = motion.vary(z, 0, w, arm, motion.opening(z))
            b = motion.vary(future, 0, w, arm, motion.opening(future))
            self.assertTrue(torch.equal(a[:, :, :6], b[:, :, :6]))
            self.assertTrue(torch.equal(a[:, :, :, :7], z[:, :, :, :7]))
            self.assertTrue(torch.equal(a[:, :, 6:], z[:, :, 6:]))
            self.assertFalse(torch.equal(a[:, :, 4:6], z[:, :, 4:6]))
