import unittest

import numpy as np
from auto_display import Stabilizer


class TestDisplay(unittest.TestCase):
    def test_bounds(self):
        for smooth in (True, False):
            control = Stabilizer(smooth=smooth)
            t = control.tables.astype(int)
            self.assertTrue(np.all(np.diff(t, axis=1) >= 0))
            self.assertTrue((t[:, 0] == 0).all() and (t[:, -1] == 255).all())
            self.assertLessEqual(np.abs(t - np.arange(256)).max(), 18)
            f = np.full((48, 64, 3), 100, dtype=np.uint8)
            self.assertTrue(np.array_equal(control(f, 0.04), f))
            g = f - 20
            for _ in range(100):
                out = control(g, 0.04)
            self.assertTrue(np.all(g == 80))
            self.assertTrue((out > 80).all() and (out <= 98).all())
            black = np.zeros_like(g)
            self.assertTrue(np.array_equal(control(black, 0.04), black))
            self.assertTrue(control.extreme)

    def test_causal(self):
        for smooth in (True, False):
            x = np.random.default_rng(41).integers(
                80, 114, (32, 48, 64, 3), dtype=np.uint8
            )

            def process(suffix, x=x, smooth=smooth):
                fn = Stabilizer(smooth=smooth)
                return [fn(p, 0.04) for p in np.concatenate((x, suffix))]

            self.assertTrue(np.array_equal(process(x)[:32], process(255 - x)[:32]))


if __name__ == "__main__":
    unittest.main()
