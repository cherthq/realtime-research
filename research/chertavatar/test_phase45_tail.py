"""The long check requires improved worst-case receipts with working delivery."""

import unittest
import pandas as pd

from phase45.tail_report import conditions, difference, review


class Guard(unittest.TestCase):
    def test_counterbalance(self):
        runs = list(conditions(True))
        self.assertEqual(len(set(runs)), 18)
        self.assertEqual(
            [p for _, p, _ in runs[:4]], ["observe", "freeze", "freeze", "observe"]
        )
        self.assertEqual(runs[-1], ("sinklong", "observe", "longc04"))

    def test_tail(self):
        s = pd.DataFrame(
            [
                dict(
                    job=name,
                    policy=policy,
                    peak_mib=60000,
                    growth=12,
                    p95=455,
                    worst=481 if policy == "freeze" else 560,
                    audio=0,
                    pictures=0,
                    late=0,
                )
                for name, policy, _ in conditions(False)
            ]
        )
        self.assertTrue(difference(s)["eligible"])
        for field, value in [
            ("audio", 1),
            ("growth", 272),
            ("worst", 561),
            ("late", 1),
        ]:
            bad = s.copy()
            bad.loc[1, field] = value
            self.assertFalse(difference(bad)["eligible"])
        more = pd.concat([bad, s.iloc[:2].assign(job="sinklong")])
        with self.assertRaises(ValueError):
            list(review(more))
