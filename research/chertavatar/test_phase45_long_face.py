import unittest
from importlib.util import find_spec

import numpy as np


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
