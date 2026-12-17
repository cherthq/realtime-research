import unittest
from types import SimpleNamespace as S

from phase45.subslot import need, substitute
from phase45.sequence import FS


class Admission(unittest.TestCase):
    def setUp(self):
        self.voice = S(samples=bytearray(17 * FS), position=0, receiving=True)
        self.r = S(
            allow_replacement=True,
            look=7,
            sent=S(position=25 * FS),
            published=37 * FS,
            queue=[],
            worker=S(buffer=self.voice),
        )
        self.clock = S(at=0.99, valid=3)
        self.plan = (S(position=57 * FS), False, 0)

    def test_partial(self):
        arg = (self.r, self.clock, (0.47, 0.33), 1.0)
        self.assertEqual(substitute(self.plan, *arg), (self.plan[0], True, 6))
        for p in [None, (self.plan[0], True, 0), (self.plan[0], True, 4)]:
            self.assertIs(substitute(p, *arg), p)
        self.clock.at = 0.85
        self.assertIs(substitute(self.plan, *arg), self.plan)
        self.clock.at = 0.99
        self.r.queue = [S(item=S(speech_samples=1))]
        self.assertIs(substitute(self.plan, *arg), self.plan)

    def test_budget_and_latest_observation(self):
        arg = (self.r, self.clock, (0.47, 0.33), 1.0)
        self.r.published = 50 * FS
        self.assertIs(substitute(self.plan, *arg), self.plan)
        self.r.published = 37 * FS
        for ticks in [14, 23, 24]:
            self.voice.samples = bytearray(ticks * FS)
            self.assertIs(substitute(self.plan, *arg), self.plan)
        self.voice.samples = bytearray(18 * FS - 1)
        self.assertEqual(substitute(self.plan, *arg)[2], 6)
        self.voice.receiving = False
        self.assertIs(substitute(self.plan, *arg), self.plan)
        with self.assertRaises(ValueError):
            need(22.998, 7, 0.47, 0.33, 0.08)
        self.assertLessEqual(
            need(24, 7, 0.47, 0.33, 0.08), need(23, 7, 0.47, 0.33, 0.08)
        )


if __name__ == "__main__":
    unittest.main()
