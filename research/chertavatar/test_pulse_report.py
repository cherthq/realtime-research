"""Check grouping of repeated frames and the special decoder intervention."""

import unittest

import pandas as pd

from pulse_report import ARMS, COLUMNS, NAMES, TRAJECTORIES, aggregate


class PulseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.DataFrame(
            [
                {
                    "pair": k,
                    "block": b,
                    "arm": arm,
                    "tick": t,
                    **dict.fromkeys(COLUMNS, i + 1),
                }
                for i, k in enumerate(sorted(TRAJECTORIES))
                for b in range(5)
                for arm in NAMES
                if b == 1 or arm in ARMS
                for t in range(32)
            ]
        )

    def test_pooled_equal_weight(self):
        per, group = aggregate(self.data)
        self.assertEqual(len(per), 102)
        self.assertEqual(len(group), 17)
        self.assertTrue(group.shirt.eq(3.5).all())

    def test_missing_decoder_result(self):
        with self.assertRaises(ValueError):
            aggregate(self.data[self.data.arm != "denoiser_only"])

    def test_duplicate_frame(self):
        with self.assertRaises(ValueError):
            aggregate(pd.concat([self.data, self.data.iloc[:1]]))
