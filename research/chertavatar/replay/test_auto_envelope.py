import unittest

import numpy as np
from auto_envelope import RULES, envelope


class TestEnvelope(unittest.TestCase):
    def test_limit(self):
        for k in range(40):
            audio = np.zeros(39, dtype=np.int16)
            audio[k:] = 5000
            for rule in RULES:
                w = envelope(audio, np.zeros(7), 1, rule, [0.0] * 4)
                for i, v in enumerate(w):
                    self.assertTrue(0.0 <= v <= 1.0)
                    if (i + 1) * 8 > k and rule != "overlap":
                        self.assertEqual(v, 0.0)
                    if k <= i * 8:
                        self.assertEqual(v, 0.0)

    def test_transfer(self):
        x = np.zeros(39)
        x[32:] = 4096
        self.assertEqual(envelope(x, x[:7], 1, "ramp", [0.0] * 4), (1, 1, 1, 0.25))
        x[:] = 0
        self.assertEqual(envelope(x, x[:7], 1, "hold", [0.0] * 4), (1.0,) * 4)
        self.assertEqual(envelope(x, x[:7], 1, "release", [0.5] * 4), (0.5,) * 4)

    def test_no_leak(self):
        with self.assertRaises(AssertionError):
            envelope(np.zeros(40), np.zeros(7), 1, "overlap", [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
