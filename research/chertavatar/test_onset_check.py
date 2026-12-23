import csv
import math
import unittest
from pathlib import Path

from onset_check import Result, check


class OnsetTest(unittest.TestCase):
    def test_ramp_and_cut(self):
        quiet = [0.0] * 10
        ramp = [0, 0.01, 0.03, 0.05, 0.07, 0.09, 0.1, 0.1, 0.1, 0.1]
        self.assertEqual(check(ramp, quiet, 4, range(10)), Result(True, False, True))
        self.assertEqual(
            check(ramp[:7] + [0] * 3, quiet, 4, range(10)), Result(True, True, True)
        )

    def test_no_future_event(self):
        self.assertEqual(
            check([0.1] * 4 + [0] * 6, [0] * 10, 4, range(10)), Result(True, True, False)
        )

    def test_on_time_at_last_allowed_position(self):
        x = [0.1] * 4 + [0, 0] + [0.1] * 4
        self.assertEqual(check(x, [0] * 10, 4, range(10)), Result(True, False, False))

    def test_display_hold_can_create_a_run(self):
        x = [0.02, 0.1, 0.1, 0.1] + [0] * 6
        self.assertFalse(check(x, [0] * 10, 4, range(10)).early)
        self.assertTrue(check(x, [0] * 10, 5, [0, 1, 2, 2, *range(3, 10)]).early)

    def test_invalid_evidence(self):
        with self.assertRaises(ValueError):
            check([math.nan] * 10, [0] * 10, 4, range(10))
        with self.assertRaises(ValueError):
            check([0] * 10, [0] * 10, 4, [0, 1, 2, 3, 3, *range(5, 10)])

    def test_paired_counts(self):
        path = Path(__file__).parent / "evidence/phase5/onsets.csv"
        with path.open(encoding="utf-8", newline="") as f:
            rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
        self.assertEqual([r["pair"] for r in rows], list(range(1, 21)))
        for r in rows:
            self.assertEqual(r["starts"], 24)
            self.assertEqual(r["blocked"], r["step_conflict"] + r["no_window"] - r["overlap"])
            self.assertLessEqual(r["blocked"], r["early"])
            self.assertGreater(2 * r["blocked"], r["early"])
        self.assertEqual(sum(r["early"] for r in rows), 383)
        self.assertEqual(sum(r["blocked"] for r in rows), 351)
