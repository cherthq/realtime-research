"""A new seed is a repeated measure on each person."""

import unittest

try:
    import numpy as np
    import pandas as pd
except ImportError:
    pd = None

from phase45.design import TRANSFER
from phase45.replicate import SEEDS, TREATMENTS, recipe


class SeedProtocol(unittest.TestCase):
    def test_seed_order_and_causal_controls(self):
        offsets = set()
        for i, seed in enumerate(SEEDS, 1):
            for arm, (_, mode, count, _) in TREATMENTS.items():
                options = recipe(i, arm)
                self.assertEqual(
                    options[options.index("--portraits") + 1].split(","), list(TRANSFER)
                )
                self.assertEqual(options[options.index("--modes") + 1], mode)
                self.assertEqual(int(options[options.index("--steps") + 1]), count)
                self.assertEqual(int(options[options.index("--seed") + 1]), seed)
                self.assertEqual("--bare" in options, arm == "u")
                self.assertEqual("--defer" in options, arm != "w")
            offsets.update(seed + int(p[-2:]) - 1 for p in TRANSFER)
        self.assertEqual(len(offsets), 32)
        with self.assertRaises(ValueError):
            recipe(0, "s")


@unittest.skipIf(pd is None, "Table tools require pandas")
class Repetition(unittest.TestCase):
    def test_summary(self):
        from phase45.seed_report import summarize

        ix = pd.MultiIndex.from_product([TRANSFER, SEEDS], names=["portrait", "seed"])
        t = pd.DataFrame({"base": 2.0, "test": np.tile([2, 4, 4, 30], 8)}, index=ix)
        score = summarize(t, True)
        self.assertEqual(score["portraits"], 8)
        self.assertEqual(score["larger"], 24)
        self.assertAlmostEqual(score["estimate"], 2)
        self.assertAlmostEqual(score["low"], 2)
        self.assertAlmostEqual(score["high"], 2)
        t.iloc[0, 0] = np.nan
        score = summarize(t, False)
        self.assertEqual(score["pairs"], 31)
        self.assertEqual(score["portraits"], 7)
        self.assertEqual(score["estimate"], 2)
        t.iloc[1, 1] = 0
        with self.assertRaises(ValueError):
            summarize(t, True)
        with self.assertRaises(ValueError):
            summarize(t.iloc[1:], False)
