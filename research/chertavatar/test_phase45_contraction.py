import unittest
from importlib.util import find_spec

import numpy as np

from phase45.contraction import activate


class ScaleCheck(unittest.TestCase):
    def test_support(self):
        d = np.array([0.33, 0.41, 0.45, 0.2])
        x = np.array([0.93, 0.95, 0.97, 0.83])
        np.testing.assert_array_equal(activate("contract", x, d), [1, 0, 0, 1])
        np.testing.assert_array_equal(activate("complement", x, d), [0, 1, 1, 0])
        np.testing.assert_array_equal(activate("extreme", x, d), [1, 0, 1, 1])
        with self.assertRaises(ValueError):
            activate("contract", x[:-1], d)

    @unittest.skipUnless(find_spec("pandas"), "table test")
    def test_window_rule(self):
        from phase45.scale_report import passed
        import pandas as pd

        data = pd.DataFrame(
            [
                dict(
                    mode=mode,
                    boundary=b,
                    blocks=length,
                    arm=name,
                    dark_ticks=0,
                    black_ticks=0,
                    repeated_pairs=0,
                    jump_ticks=1,
                )
                for mode in ("fast", "whole")
                for b, length in ((1110, 15), (1144, 12), (1188, 17))
                for name in ("plain", "weak", "contract")
            ]
        )
        self.assertTrue(passed(data, "contract"))
        with self.assertRaises(ValueError):
            passed(data.iloc[1:], "contract")
        data.loc[2, "dark_ticks"] = 1
        self.assertFalse(passed(data, "contract"))
        data.loc[2, ["dark_ticks", "jump_ticks"]] = [0, 2]
        self.assertFalse(passed(data, "contract"))

    @unittest.skipUnless(find_spec("torch"), "tensor test")
    def test_only_contracting_codes_change(self):
        from phase45.illumination import construct
        import torch

        anchor = torch.tensor([-1.0, 1.0]).view(1, 2, 1).repeat(4, 1, 128)
        x = anchor[:2].clone()
        x[0] *= 0.8
        x += 0.43
        g = construct(anchor, "contract", None)
        g.reset(anchor)
        self.assertIsNone(g(2, 0, x))
        y = g(3, 0, x)
        self.assertTrue(torch.equal(y[1], x[1]))
        self.assertTrue(torch.allclose(y[0], anchor[0] * 0.8 + 0.12, atol=1e-6))
        self.assertTrue(torch.equal(y[0], g(3, 0, x[:1])[0]))
        self.assertEqual(g.info()["actions"], 2)
        g.reset(anchor)
        self.assertEqual(g.info()["actions"], 0)
