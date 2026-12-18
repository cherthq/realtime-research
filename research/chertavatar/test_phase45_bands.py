import unittest

import numpy as np

from phase45.bands import Layout, basis, spatial_term
from phase45.exposure import Guard


try:
    import torch
except ImportError:
    torch = None


class Anchoring(unittest.TestCase):
    def test_projection_preserves_dc_and_rejects_unrelated_band(self):
        q = basis()
        np.testing.assert_allclose(q.T @ q, np.eye(8), atol=1.0e-10)
        np.testing.assert_allclose(q.sum(axis=0), 0, atol=1.0e-10)
        wave = np.cos((np.arange(16) + 0.5) * np.pi * 4 / 16)
        np.testing.assert_allclose(np.tile(wave, 12) @ q, 0, atol=1.0e-10)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_independent_bounded_exposure_events(self):
        seed = torch.Generator().manual_seed(963)
        a = torch.randn((4, 192, 128), generator=seed)
        x = torch.randn((2, 192, 128), generator=seed)
        x[1].add_(0.7)
        y = x.to(torch.bfloat16)
        weight = torch.tensor([0.0, 1.0])
        q = torch.tensor(basis(), dtype=torch.float32)
        target = a.mean(0, keepdim=True)
        raw, moved = [
            spatial_term(x, target, q, torch.tensor(0.4), weight, arm)
            for arm in (False, True)
        ]
        self.assertTrue(torch.all(raw[0] == 0))
        self.assertLess(float(raw[1].square().mean().sqrt()), 0.02401)
        self.assertGreater(float(raw[1].square().mean().sqrt()), 0.0239)
        torch.testing.assert_close(moved.norm(), raw.norm())
        torch.testing.assert_close(
            raw.mean(1), torch.zeros_like(raw[:, 0]), atol=1.0e-6, rtol=0
        )
        self.assertFalse(torch.allclose(raw, moved))
        expected = q @ (q.T @ (target[0] - x[1]))
        torch.testing.assert_close(
            raw[1] / raw[1].norm(), expected / expected.norm(), atol=1.0e-6, rtol=0
        )
        weak = Guard(a, "weak")
        weak.reset(a)
        base = weak(3, 0, y)
        self.assertEqual(weak.info()["actions"], 1)
        for name in ("layout", "offset"):
            mode = Layout(a, name)
            mode.reset(a)
            self.assertIsNone(mode(2, 0, y))
            result = mode(3, 0, y)
            self.assertEqual(mode.info(), weak.info())
            self.assertTrue(torch.equal(result[0], y[0]))
            self.assertFalse(torch.equal(result[1], base[1]))
            more = y.clone()
            more[0] += 1.0
            self.assertTrue(torch.equal(result[1], mode(3, 0, more)[1]))
