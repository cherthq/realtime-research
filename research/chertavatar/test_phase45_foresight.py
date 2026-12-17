import unittest

import numpy as np

from phase45 import foresight as m
from phase45.sequence import FS
from phase45.arrival import Arrivals


class ProvisionalTest(unittest.TestCase):
    def test_expand_only_uses_received_ticks(self):
        seen = []
        x = np.arange(39 * FS, dtype=np.int16)

        def get(n):
            seen.append(n)
            return x[: n * FS]

        stream = Arrivals("expand", 0, get)
        self.assertEqual(stream.packet().size, FS * 23)
        for step, elapsed in enumerate((0.0, 39.99, 80.0, 714.0)):
            if stream.offer(step, elapsed):
                y = stream.packet()
                self.assertLessEqual(y.size, FS * (23 + int(elapsed // 40)))
                np.testing.assert_array_equal(y, x[: len(y)])
        self.assertEqual(seen, [23, 25, 39])
        self.assertEqual(stream.offsets, [7, 7, 9, 23])
        with self.assertRaises(ValueError):
            Arrivals("expand", 16, get)

    def test_restricted_prefix(self):
        x = np.random.default_rng(184).integers(-32768, 32768, 39 * FS, np.int16)
        for mode in m.CAUSAL:
            y = m.support(x, 0, 0, mode)
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, x.dtype)
            np.testing.assert_array_equal(y[: 23 * FS], x[: 23 * FS])
            np.testing.assert_array_equal(y, m.support(x[: 23 * FS], 0, 0, mode))
            np.testing.assert_array_equal(m.support(x, 16 * FS, 1, mode), x[16 * FS :])
            self.assertGreater(np.ptp(y[23 * FS :].astype(int)), 1000)
            with self.assertRaises(ValueError):
                m.extend(x[: 23 * FS], mode, x[23 * FS :])
        for mode in m.OFFLINE:
            np.testing.assert_array_equal(m.support(x, 0, 0, mode), x)
            with self.assertRaises(ValueError):
                m.support(x[: 23 * FS], 0, 0, mode)
        self.assertEqual(m.support(x, 0, 0, "oracle").shape, (23 * FS,))

    def test_release_integrity(self):
        try:
            from phase45.extension_report import verify_receipt
        except ImportError as e:
            if e.name == "pandas":
                self.skipTest("Install pandas for the release report")
            raise
        first = dict(elapsed=[0, 90, 145, 225], ticks=[7, 9, 10, 12], updates=3)
        item = dict(reads=[first, {}], front=300)
        np.testing.assert_array_equal(verify_receipt(item), first["ticks"])
        first["ticks"][-1] = 13
        with self.assertRaises(ValueError):
            verify_receipt(item)

    def test_quiet_never_guesses(self):
        x = np.full(23 * FS, -20000, np.int16)
        x[-2 * FS :] = 321
        for mode in m.CAUSAL:
            self.assertFalse(m.extend(x, mode)[x.size :].any())
        x[-2 * FS :] = 330
        for mode in m.CAUSAL:
            self.assertTrue(m.extend(x, mode)[x.size :].any())

    def test_taper_and_amplitude(self):
        x = np.full(23 * FS, 8192, np.int16)
        x[9 * FS : 12 * FS] = 4096
        wave = m.extend(x, "echo")[x.size :]
        reflected = m.extend(x, "reflect")[x.size :]
        room = m.extend(x, "room")[x.size :]
        self.assertEqual(wave[0], 0)
        self.assertEqual(wave[8 * FS], 4096)
        self.assertFalse(np.array_equal(wave, reflected))
        np.testing.assert_allclose(room, reflected / 8, atol=1)


if __name__ == "__main__":
    unittest.main()
