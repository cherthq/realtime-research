import unittest

try:
    import torch
except ImportError:
    torch = None

from phase45 import illumination as il


@unittest.skipIf(torch is None, "need torch")
class ExposureBasis(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(48)
        self.anchor = torch.randn(4, 192, 128, generator=gen)
        self.anchor -= self.anchor.mean(1, keepdim=True)
        self.means = torch.zeros(5, 128)
        self.means[1, 0] = 0.5
        self.means[2:, :3] = torch.eye(3) * 0.5

    def test_only_mean_reduced(self):
        x = self.anchor.clone()
        x[0, :, 0] += 0.55
        x[2, :, 0] -= 0.6
        g = il.construct(self.anchor, "luma", self.means)
        self.assertIsNone(g(2, 0, x))
        y = g(3, 0, x)
        self.assertEqual(g.info()["actions"], 1)
        self.assertTrue(torch.equal(x[1:], y[1:]))
        self.assertAlmostEqual(y[0, :, 0].mean().item(), 0.07, places=5)
        self.assertTrue(torch.equal(x[:, :, 1:], y[:, :, 1:]))
        self.assertLess(float((y[0, :, 0] - x[0, :, 0]).std()), 1e-6)
        self.assertTrue(
            torch.equal(il.construct(self.anchor, "luma_if", self.means)(3, 0, x), x)
        )
        ctrl = il.construct(self.anchor, "turned", self.means)(3, 0, x)
        self.assertTrue(torch.equal(ctrl[:, :, 0], x[:, :, 0]))
        self.assertAlmostEqual(ctrl[0, :, 17].mean().item(), -0.48, places=5)

    def test_bounded_color_and_replay(self):
        x = self.anchor.clone()
        x[3, :, :3] += torch.tensor([1.3, 0.4, 0.02])
        g = il.construct(self.anchor, "tint", self.means)
        y = g(3, 0, x)
        torch.testing.assert_close(
            y[3, :, :3].mean(0), torch.tensor([0.45, 0.07, 0.02]), atol=1e-5, rtol=0
        )
        g.reset(self.anchor)
        y2 = torch.cat((g(3, 0, x[:2]), g(3, 1, x[2:])))
        torch.testing.assert_close(y2, y)
        self.assertEqual(g.info()["actions"], 1)
        with self.assertRaises(ValueError):
            il.construct(self.anchor, "luma", None)
        self.assertIsNone(il.setup(None, None, ["weak", "plain"]))


if __name__ == "__main__":
    unittest.main()
