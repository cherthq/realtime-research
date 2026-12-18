import unittest

from phase45.metronome import PERIOD, wait_for


class Slots(unittest.TestCase):
    def test_absolute_releases(self):
        now = [1.0]

        def sleep(t):
            self.assertGreater(t, 0)
            now[0] += t

        def measured(i):
            return wait_for(1 + i * PERIOD, clock=lambda: now[0], pause=sleep)

        self.assertEqual(measured(0), 1)
        now[0] += 0.7
        self.assertAlmostEqual(measured(1), 1.7)
        now[0] += 0.34
        self.assertAlmostEqual(measured(2), 2.28)
        self.assertAlmostEqual(measured(3), 2.92)
