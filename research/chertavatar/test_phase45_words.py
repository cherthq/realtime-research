import unittest
from importlib.util import find_spec

import numpy as np

from phase45.word_clock import FS, bounds, clipped, display


class ClipClock(unittest.TestCase):
    def test_fixed_support(self):
        a, b = bounds(dict(frames=230), 25 * FS, 100 * FS - 5)
        self.assertEqual((a, b), (10, 115))
        g = clipped(np.ones(101, bool), a, 25 * FS, 100 * FS - 5)
        self.assertEqual(np.flatnonzero(g).tolist(), list(range(13, 88)))
        self.assertFalse(clipped(np.zeros(101, bool), a, 25 * FS, 100 * FS).any())
        with self.assertRaises(ValueError):
            bounds(dict(frames=90), 25 * FS, 100 * FS)

    def test_dropped_frame_held_including_first(self):
        out = display(10, 49)
        self.assertTrue(np.array_equal(out[:2], [9, 11]))
        self.assertTrue(np.array_equal(out[24:26], [34, 34]))
        self.assertEqual(display(35, 38)[0], 34)
        self.assertTrue(all((89 + out) % 25 != 24))

    @unittest.skipUnless(find_spec("pandas"), "table test")
    def test_matching(self):
        import pandas as pd
        from phase45.word_report import observations, roster, pair

        df = pd.DataFrame(
            [
                dict(
                    key=k,
                    clip=i,
                    start=15 * FS + i * 10,
                    stop=22 * FS + i * 10,
                    job=j,
                    status="ok",
                    windows=12,
                    lag_ms=0,
                    early=-120,
                    late=120,
                    distance=2.0,
                    wrong=3.0,
                    best=2.0,
                    separation=0.1,
                )
                for k in range(61, 81)
                for i in range(4)
                for j in ("first", "second")
            ]
        )
        z = observations(df)
        self.assertEqual(roster(z).shape, (80, 2))
        r = list(pair(z, ["first", "second"], "first", "second", "two"))
        self.assertTrue(all(t["estimate"] == 0 and t["cases"] == 20 for t in r))
        with self.assertRaises(ValueError):
            observations(df.iloc[1:])
        df.loc[2, "lag_ms"] = 13
        with self.assertRaises(ValueError):
            observations(df)
