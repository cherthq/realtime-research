"""Regression checks for offsets, release order and early stop."""

import unittest
from collections import Counter

from phase45.coexist import plan, trials
from phase45.design import TRANSFER


class ClockTests(unittest.TestCase):
    def test_early_deadline_first(self):
        self.assertEqual(
            list(plan(0, 1)),
            [(0, "front", 0, 640), (0, "whole", 0, 1280), (0, "back", 640, 640)],
        )
        self.assertEqual(
            list(plan(640, 2))[-3:],
            [(1, "front", 1280, 640), (1, "back", 1920, 640), (1, "whole", 1920, 1280)],
        )
        with self.assertRaises(ValueError):
            list(plan(320, 2))
        with self.assertRaises(ValueError):
            list(plan(640, 0))

    def test_balanced(self):
        self.assertEqual([o for o, _ in trials(True)], [0, 640])
        self.assertEqual(len(trials(False)), 16)
        self.assertEqual(
            Counter((p, c, offset) for offset, pair in trials(False) for p, c in pair),
            Counter(
                (p, c, off)
                for p in TRANSFER
                for c in ("mixed", "quiet")
                for off in (0, 640)
            ),
        )

    def test_include_cooling_in_the_actual_wall_clock(self):
        for offset in [0, 640]:
            normal = list(plan(offset, 24))
            bursts = list(plan(offset, 24, True))
            self.assertEqual(len(bursts), 72)
            for (i, part, when, limit), (j, name, start, deadline) in zip(
                normal, bursts, strict=True
            ):
                self.assertEqual((i, part, limit), (j, name, deadline))
                self.assertEqual(start - when, (i // 6) * 10000)
        with self.assertRaises(ValueError):
            list(plan(0, 6, True))

    def test_stop(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not installed")
        from phase45.coexist_report import order, summary

        data = pd.DataFrame(
            list(order(True, 1)),
            columns=["trial", "offset", "i", "part", "portrait", "release", "limit"],
        )
        data["test"] = "pilot"
        data["service"] = 200.0
        data["queue"] = data.part.eq("whole") * 200.0
        data["late"] = False
        with self.assertRaises((AssertionError, ValueError)):
            list(summary(data))
        data.loc[17, "late"] = True
        data.loc[17, "service"] = 642.0
        self.assertEqual(sum(r["late"] for r in summary(data)), 1)
        data.loc[16, "queue"] = 42.0
        with self.assertRaises((AssertionError, ValueError)):
            list(summary(data))
