import unittest

try:
    import torch
except ImportError:
    torch = None

from phase45 import noise_axis as axis


@unittest.skipIf(torch is None, "need torch")
class Projection(unittest.TestCase):
    def test_disjoint(self):
        gen = torch.Generator().manual_seed(1772)
        x, y = torch.randn(2, 4, 192, 128, generator=gen)
        q = axis.basis(torch.randn(5, 128, generator=gen))
        arms = {k: axis.transfer(x, y, k, q) for k in axis.CELLS}
        torch.testing.assert_close(arms["dc3"] + arms["dcprev"] - x, arms["dc"])
        for k in ["lum", "rgb"]:
            torch.testing.assert_close(
                arms[k + "3"] + arms[k + "Rest"] - x, arms["dc3"]
            )
        for k in set(arms) - {"dcprev", "dc"}:
            self.assertTrue(torch.equal(arms[k][:3], x[:3]))
        torch.testing.assert_close(arms["ac3"][-1] + arms["dc3"][-1] - x[-1], y[-1])
        torch.testing.assert_close(arms["dc3"][-1].mean(0), y[-1].mean(0))
        torch.testing.assert_close(arms["ac3"][-1].mean(0), x[-1].mean(0))
        self.assertFalse(torch.allclose(arms["lum3"], arms["turn3"]))
        self.assertTrue(torch.equal(x, axis.transfer(x, x, "lum3", q)))
        self.assertEqual(
            axis.transfer(x.bfloat16(), y.bfloat16(), "lum3", q).dtype, torch.bfloat16
        )


if __name__ == "__main__":
    unittest.main()
