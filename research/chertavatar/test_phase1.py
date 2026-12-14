"""Synthetic checks for common timing and pairing mistakes. No private inputs."""

import unittest

import numpy as np

import phase1


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.ticks = np.arange(66)
        self.row = {
            "cut": 36,
            "pause": [0.812, 1.548],
            "offset": 60,
            "reference": self.gap(35),
            "gaps": self.gap(36),
        }

    def gap(self, start):
        return 0.2 * (self.ticks >= start)

    def check(self, **values):
        return phase1.timing(dict(self.row, **values), self.ticks)

    def test_sign_and_clock(self):
        a = self.check()
        b = self.check(offset=65)
        self.assertEqual(a["signed"], 40)
        self.assertEqual(b["signed"], a["signed"])
        self.assertEqual(a["opening"], 96)
        self.assertEqual(a["boundary"], 1)
        self.assertEqual(b["boundary"], 0)
        self.assertEqual(b["ref"] - a["ref"], 5)
        self.assertEqual(self.check(gaps=self.gap(32))["signed"], -120)

    def test_censored(self):
        a = self.check(gaps=self.gap(26))
        self.assertEqual((a["edge"], a["miss"], a["detected"]), (1, 0, 0))
        self.assertTrue(np.isnan(a["boundary"]))
        b = self.check(gaps=self.gap(60))
        self.assertEqual((b["edge"], b["miss"], b["detected"]), (0, 1, 0))
        self.assertTrue(np.isnan(b["absolute"]))
        self.assertEqual(b["missed_active"], 10)

    def test_presentation_selection(self):
        r = dict(self.row, offset=50)
        k = self.ticks[(89 + 50 + self.ticks) % 25 != 24]
        self.assertNotIn(35, k)
        self.assertEqual(phase1.timing(r, k)["signed"], 0)
        self.assertEqual(phase1.timing(r, self.ticks)["signed"], 40)

    def test_pause_and_two_tick_close(self):
        g = self.gap(0)
        g[[21, 24, 25]] = 0
        r = self.check(gaps=g)
        self.assertEqual(r["closure_ms"], 160)
        self.assertEqual((r["quiet_n"], r["false_open"]), (12, 10))


if __name__ == "__main__":
    unittest.main()
