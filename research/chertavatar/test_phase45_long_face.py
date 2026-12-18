import unittest
from importlib.util import find_spec

import numpy as np


class Windows(unittest.TestCase):
    def test_excerpts_retain_source_timing(self):
        from phase45.review_video import windows
        from phase45.horizon import count, sample

        seen = set()
        for t, first, last, audible, indices in windows():
            seen.add(t)
            self.assertEqual(len(audible), len(indices))
            self.assertEqual(indices[0], audible[0])
            self.assertTrue(np.all((89 + indices) % 25 != 24))
            self.assertTrue(np.all((indices <= audible) & (audible <= indices + 1)))
            self.assertEqual(audible[-1] + 1, last * 32)
            for i in range(first, last):
                self.assertEqual(len(sample(i, count(1800))), 32)
        self.assertEqual(seen, {0, 30, 60, 300, 600, 1800})


@unittest.skipUnless(find_spec("pandas"), "need pandas for profile reports")
class Silent(unittest.TestCase):
    def test_sparse_endpoints_cannot_validate_closure(self):
        from phase45.long_face import duration

        self.assertEqual(
            duration([0, 1, 2, 3, 4, 9, 10, 11, 12, 13], np.full(10, 0.42))[
                "partial_ms"
            ],
            0,
        )
        s = duration(np.arange(10), np.linspace(0.3, 0.55, 10))
        self.assertEqual(s, dict(prolonged_ms=400, partial_ms=320, longest_ms=400))

    def test_same_first_cycle_and_track_intersection(self):
        from phase45.long_face import CORE, UNIFORM, DENSE, TICK, index

        x = np.ones((len(TICK), 3))
        y = x.copy()
        y[:, 0:2] = 0.45
        y[CORE, 2] = 0
        y[UNIFORM & (TICK < 100)] = np.nan
        observed = list(index(x, y, np.ones(len(TICK), bool)))
        self.assertEqual(observed[0]["n"], 5600)
        self.assertEqual(DENSE.sum(), 928)
        self.assertEqual(observed[0]["paired"], observed[4]["paired"])
        self.assertLess(observed[4]["paired"], 5600)
        self.assertEqual(observed[0]["quiet"], 14 * 56)
        self.assertEqual(observed[4]["open_fraction"], 0)
        self.assertEqual(observed[0]["low_fraction"], 0)
        self.assertEqual(observed[4]["low_fraction"], 1)
