import unittest

import numpy as np
from auto_watch import Watch


class TestWatch(unittest.TestCase):
    def test_gradual_decline(self):
        stable = early = Watch()
        for i in range(4):
            y = np.linspace(100 - 3 * i, 97 - 3 * i, 32)
            stable, chosen, fired = stable.step(y, True, i, i - 1, "stable")
            early, _, old = early.step(y, True, i, i - 1, "early")
            self.assertFalse(old)
            self.assertEqual(fired, i == 3)
            self.assertEqual(chosen, -1 if fired else i)

    def test_refresh_during_stability_and_recover(self):
        w = Watch()
        for i in range(6):
            w, value, fired = w.step(np.full(32, 120), True, i, i - 1, "stable")
            self.assertEqual(value, i)
            self.assertFalse(fired)
        for i in (0, 50):
            w, chosen, fired = w.step(np.full(32, i), True, "dark", "bad", "stable")
            self.assertTrue(fired)
            self.assertEqual(chosen, 3)
        w, chosen, fired = w.step(np.full(32, 120), True, "good", 3, "stable")
        self.assertFalse(fired)
        self.assertEqual(chosen, "good")

    def test_speech_resets_even_if_dark(self):
        for arm in ("stable", "early", "control"):
            w, chosen, fired = Watch("old", 120, 5).step(
                np.linspace(100, 0, 32), False, "new", "old", arm
            )
            self.assertEqual((w, chosen, fired), (Watch(), "new", False))

    def test_single_drop_and_unchanged_control(self):
        for arm in ("stable", "early", "control"):
            _, chosen, fired = Watch().step(
                np.linspace(90, 80, 32), True, "out", "in", arm
            )
            self.assertEqual(fired, arm != "control")
            self.assertEqual(chosen, "out" if arm == "control" else "in")

    def test_invalid_input(self):
        for y in (np.zeros(31), np.full(32, np.nan)):
            with self.assertRaises(ValueError):
                Watch().step(y, True, 0, 1, "stable")
        with self.assertRaises(ValueError):
            Watch().step(np.ones(32), True, 0, 1, "wrong")
