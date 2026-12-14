"""Validate display cadence, missing landmarks, and detector-only perturbations."""

import unittest

import numpy as np

from auto_prospect_report import lengths, longest, summarize
from auto_prospect_stress import alert, transform


class TestProspect(unittest.TestCase):
    def test_no_join_at_gap(self):
        self.assertEqual(lengths([1, 1, 0, 1, 1, 1]).tolist(), [2, 3])
        self.assertEqual(longest([]), 0)
        self.assertEqual(longest([0, 0]), 0)

    def test_dark_scene_and_missing_measurements(self):
        rows = []
        for i in range(10, 100):
            ticks = [j for j in range(32) if (89 + i * 32 + j) % 25 != 24]
            rows.append(
                {
                    "i": i,
                    "ticks": ticks,
                    "who": "test",
                    "arm": "control",
                    "alarm": False,
                    "luma": [44.0] * len(ticks),
                    "gaps": [None] * len(ticks),
                    "ms": 500,
                    "seam": 1.0,
                    "within": 1.0,
                }
            )
        values = summarize(rows, 10, 90, 2)
        self.assertEqual(values["under64"], 2458)
        self.assertEqual(values["below_half"], 0)
        self.assertIsNone(values["open_pct"])
        self.assertIsNone(values["burst_cross_ms"])
        self.assertIsNone(values["burst_span"])
        rows[4]["luma"][:5] = [0] * 5
        rows[4]["gaps"][:5] = [0.12, 0.12, None, 0.12, 0.12]
        values = summarize(rows, 10, 90, 2)
        self.assertEqual(values["longest_half"], 5)
        self.assertEqual(values["longest_open"], 2)
        self.assertEqual(values["valid"], 4)

    def test_perturbation_changes_only_copy(self):
        y = np.full((80, 32), 45.0)
        changed = transform(y, "fade_90")
        self.assertTrue((y == 45).all())
        self.assertTrue((changed[:10] == y[:10]).all())
        self.assertIsNone(alert(changed, [False] * 80, "stable"))
        self.assertIsNotNone(alert(changed, [True] * 80, "stable"))
        self.assertIsNone(alert(y, [True] * 80, "stable"))
