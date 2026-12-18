import unittest

import numpy as np

from phase45 import challenge, horizon, long_face, sequence


class Challenge(unittest.TestCase):
    def test_mix(self):
        samples = [np.full(160 * sequence.FS, i + 1, dtype=np.int16) for i in range(4)]
        original = sequence.mix(samples)
        p = horizon.repeat_mix(original)
        self.assertEqual(p.shape, (800 * sequence.FS,))
        p = p.reshape(800, -1)
        np.testing.assert_equal((p > 0).sum(), 640 * sequence.FS)
        self.assertTrue(np.all(p[challenge.TICK[challenge.QUIET] % 800] == 0))
        self.assertTrue(p[754].min() == 4 and not p[755:].any())
        with self.assertRaises(ValueError):
            horizon.repeat_mix(original[1:])

    def test_paired(self):
        self.assertTrue(np.isnan(challenge.interval([0, 1], [0, 0])["ratio"]))
        self.assertTrue(np.isnan(challenge.interval([0, 0], [0, 0])["ratio"]))
        x = challenge.interval([0, 0, 500], [1, 2, 1])
        self.assertEqual((x["ratio"], x["new"], x["better"]), (125.0, 2, 1))
        self.assertTrue(x["high"] > 0)

    def test_length(self):
        for ticks, quiet, cycles in [
            (long_face.TICK, long_face.CORE, 56),
            (challenge.TICK, challenge.QUIET, 28),
        ]:
            score = np.ones((len(ticks), 3))
            visible = np.ones(len(ticks), dtype=bool)
            d = list(long_face.index(score, score, visible, ticks, quiet))
            self.assertEqual(len(d), 8)
            self.assertEqual(d[0]["paired"], cycles * 100)
            self.assertEqual(d[1]["paired"], 400)
            self.assertEqual(d[2]["paired"], 400)
            self.assertEqual(d[3]["paired"], 928)
            self.assertGreater(d[1]["quiet"], 0)
