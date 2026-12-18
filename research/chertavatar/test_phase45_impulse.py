import unittest

try:
    import torch
except ImportError:
    torch = None

from phase45 import impulse


@unittest.skipIf(torch is None, "need torch")
class Impulse(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(712)
        self.mask = torch.rand((1, 192, 1), generator=rng)
        self.mask[:, :125, :] = 0
        self.history = torch.randn((2, 192, 128), generator=rng)
        self.now = torch.randn((2, 192, 128), generator=rng)

    def test_bound_space_mean_and_mask(self):
        a, b = self.now, self.history
        scale = (b - b.mean(1, True)).square().mean((1, 2)).sqrt().mean()
        for source in ("prior", "within"):
            y = impulse.update(a, b, self.mask, source, 0.5)
            self.assertLessEqual(
                float((a - y).square().mean((1, 2)).sqrt().max()),
                float(scale * 0.06001),
            )
            self.assertTrue(torch.equal(a[:, :125], y[:, :125]))
            self.assertLess(float((a - y).mean(1).abs().max()), 1e-7)
            self.assertGreater(float((a - y).abs().max()), 1e-3)
            if source == "within":
                self.assertLess(float((y.mean(0) - a.mean(0)).abs().max()), 5e-7)

    def test_no_change_if_no_motion(self):
        x = self.now[:1].repeat(2, 1, 1)
        for source in ("prior", "within"):
            self.assertTrue(
                torch.equal(x, impulse.update(x, x, self.mask, source, 0.5))
            )

    def test_symmetry_and_late_steps(self):
        def apply(gain, part, t=0):
            return impulse.intervene(
                t,
                part,
                self.now,
                past=self.history,
                mask=self.mask,
                source="prior",
                weight=gain,
            )

        y = apply(0.5, 0)
        self.assertTrue(torch.equal(y, apply(0.5, 1)))
        self.assertTrue(torch.allclose(y + apply(-0.5, 0), self.now * 2, atol=5e-7))
        self.assertIsNone(apply(0.5, 0, 2))
        self.assertIsNone(apply(0.5, 1, 3))

    def test_local_units(self):
        x = self.now.bfloat16()
        self.assertEqual(
            impulse.update(x, self.history, self.mask, "prior", 0.25).dtype, x.dtype
        )
        with self.assertRaises(ValueError):
            impulse.update(x[:1], self.history, self.mask, "within", 0.5)
