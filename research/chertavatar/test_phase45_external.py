"""Public-input arithmetic, without any external network access or new assets."""

import unittest

import numpy as np

from phase45.external import pad, ticks
from phase45.external_read import envelope, lag, scores
from phase45.fixtures import place


class ExternalStudy(unittest.TestCase):
    def test_real_durations(self):
        total, blocks, samples = 0, 0, 0
        for seconds in (15, 30, 60, 120, 300):
            n = 25 * seconds
            sound = np.zeros(n * 1920, dtype=np.int16)
            sound[-1] = 42
            result = pad(sound)
            self.assertEqual(len(result) // 1920, (n + 31) // 32 * 32 + 7)
            self.assertEqual(result[len(sound) - 1], 42)
            self.assertFalse(result[len(sound) :].any())
            sel, face, iqa = ticks({"frames": n, "spans": [(48000, 144000)]})
            self.assertTrue(np.all((sel + 89) % 25 != 24))
            self.assertTrue(np.all(sel < n))
            self.assertEqual(len(iqa), n // 32 * 2)
            self.assertEqual(len(face[(face >= 25) & (face < 75)]), 48)
            total += n * 4
            blocks += 4 * ((n + 31) // 32)
            samples += 4 * len(iqa)
        self.assertEqual(total, 52500)
        self.assertEqual(blocks, 1648)
        self.assertEqual(samples, 3256)

    def test_schedule(self):
        x = np.full(960, np.int16(9), np.int16)
        a, s = place(100, [(0, x), (80, x)])
        self.assertEqual(s, [[0, 960], [3840, 4800]])
        self.assertEqual(a.sum(), 960 * 18)
        for clips in ([(81, x)], [(0, x), (19, x)], [(25, x), (0, x)]):
            with self.assertRaises(ValueError):
                place(100, clips)

    def test_shift_and_coverage(self):
        n = 375
        x = np.zeros(n * 1920, np.int16)
        x[70 * 1920 : 110 * 1920] = (
            np.random.default_rng(5)
            .integers(50, 30000, (40, 1), dtype=np.int16)
            .repeat(1920)
        )
        _, env = envelope(x)
        curve = lag(np.r_[np.zeros(4), env[:-4]], env, np.ones(n, bool))
        self.assertEqual(max(curve, key=curve.get), 4)
        case = dict(key="x", frames=n, spans=[[70 * 1920, 110 * 1920]])
        _, face, _ = ticks(case)
        observations = [dict(ok=1, left=0.2, right=0.2, gape=env[t] / 8) for t in face]
        z = scores(case, x, face.tolist(), observations)
        self.assertEqual((z["lag_ms"], z["shifted_ms"]), (0, 120))
        self.assertEqual((z["clear"], z["seen"]), (1, 1))
        self.assertAlmostEqual(z["correlation"], 1)
        blind = scores(case, x, face.tolist(), [dict(ok=0)] * len(face))
        self.assertEqual(blind["coverage"], 0)
        self.assertEqual(blind["clips"], 1)
        self.assertIsNone(blind["correlation"])
