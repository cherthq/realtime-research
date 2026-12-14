"""CPU checks for the one-render repair independent of the diffusion stack."""

import unittest

import torch
from auto_net import FAMILY, Repair, apply


class TestRepair(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(144)
        self.x = torch.randn(2, 128, 4, 12, 16, dtype=torch.bfloat16)
        self.w = torch.tensor([[0.0, 1.0, 0.0, 0.25], [1.0, 0.0, 0.0, 0.0]])

    def test_noop_and_gradients(self):
        for kind in FAMILY:
            net = Repair(kind, width=16)
            args = self.x, self.x * 0.8, self.x * 0.7, self.w
            trial = net(*args)
            self.assertTrue(torch.equal(apply(self.x, trial, 0), self.x))
            (trial - self.x.float()).square().mean().backward()
            self.assertGreater(net.out.weight.grad.abs().max().item(), 0)
            with torch.no_grad():
                net.out.weight.add_(net.out.weight.grad, alpha=-1.0e4)
                net.zero_grad(set_to_none=True)
            net(*args).square().mean().backward()
            for parameter in net.parameters():
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_protect(self):
        shown = self.x.clone()
        keep = torch.zeros(1, 1, 1, 12, 16)
        keep[:, :, :, 5:7, 5:7] = 1.0
        hist = apply(shown, torch.ones_like(shown).float(), keep)
        self.assertEqual(hist.dtype, shown.dtype)
        self.assertTrue(torch.equal(hist[..., 5:7, 5:7], shown[..., 5:7, 5:7]))
        self.assertFalse(torch.equal(hist, shown))
        self.assertTrue(torch.equal(shown, self.x))

    def test_feature_contract(self):
        past, coarse = self.x * 0.7, self.x * 0.8
        for i, variant in enumerate(FAMILY):
            net = Repair(variant, width=16)
            with torch.no_grad():
                torch.nn.init.normal_(net.out.weight)
                pred = net(self.x, past, coarse, self.w)
                self.assertEqual(
                    torch.equal(pred, net(self.x, -past, coarse, self.w)), i == 0
                )
                self.assertEqual(
                    torch.equal(pred, net(self.x, past, -coarse, self.w)), i <= 1
                )
                self.assertFalse(
                    torch.equal(pred, net(self.x, past, coarse, 1 - self.w))
                )


if __name__ == "__main__":
    unittest.main()
