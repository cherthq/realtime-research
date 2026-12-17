import unittest

from phase45.anchor import LEAD, boundaries


class Allocation(unittest.TestCase):
    def test_allocation(self):
        for mode, lead in LEAD.items():
            spans = boundaries(251, 2001, 4, mode)
            self.assertEqual(len(spans), 63)
            self.assertEqual((spans[0][0], spans[-1][-1]), (0, 2001))
            self.assertEqual([q[1] for q in spans[:-1]], [q[0] for q in spans[1:]])
            visual = [25 + 32 * j for j in range(62)]
            offsets = [
                end - vis for (_, end), vis in zip(spans[:-1], visual, strict=True)
            ]
            if lead is not None:
                self.assertEqual(offsets, [lead] * 62)
            else:
                self.assertEqual(offsets[0], 7)
                self.assertEqual(offsets[-1], 1)
                self.assertEqual(set(offsets), set(range(1, 8)))

    def test_malformed(self):
        for k, n in [(2, 7), (0, 1), (251, 2000)]:
            with self.assertRaises(ValueError):
                boundaries(k, n, 4, "zero")
        with self.assertRaises(ValueError):
            boundaries(251, 2001, 4, "bogus")

    def test_partial_curve(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Install pandas for offline comparison")
        from phase45.anchor_read import spans

        idx = range(0, 2000, 250)
        base = pd.Series([-40, 0, 0, None, 80, 120, 160, 200], index=idx)
        trial = pd.Series([-40, 0, 0, None, -40, None, -40, -40], index=idx)
        row = spans(trial, base)
        self.assertEqual(row["gain_ms"], 200)
        self.assertEqual(row["missing"], 1)
        self.assertEqual(row["span_ms"], 40)
        with self.assertRaises(ValueError):
            spans(trial.iloc[:5], base)


if __name__ == "__main__":
    unittest.main()
