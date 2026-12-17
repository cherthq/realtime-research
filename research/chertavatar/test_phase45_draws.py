import unittest

import numpy as np

from importlib.util import find_spec


@unittest.skipUnless(find_spec("pandas"), "Requires pandas")
class NoiseRisk(unittest.TestCase):
    def test_ties(self):
        from phase45.draw_report import rank_auc

        s = np.array([0.0, 1.0, 0.0, 0.0])
        y = np.array([1, 1, 0, 0]).astype(bool)
        self.assertEqual(rank_auc(s, y), 0.75)
        self.assertEqual(rank_auc(-s, y), 0.25)
        self.assertIsNone(rank_auc(s, s > 3))
        with self.assertRaises(ValueError):
            rank_auc(np.array([np.nan]), np.array([False]))

    def test_episodes(self):
        from phase45.draw_report import outcomes

        dark = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1]).astype(bool)
        s = np.array([5, 0, 4, 0, 4, 5, 0, 4, 0, 4, 0], float)
        r = outcomes(dark, s, 1)
        self.assertEqual((r["positive"], r["negative"]), (3, 3))
        self.assertEqual((r["openings"], r["caught"]), (2, 2))
        self.assertEqual((r["flagged"], r["false"]), (3, 1))
