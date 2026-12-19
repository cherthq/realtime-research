import unittest
import numpy as np
from phase45.chroma import patches, summarize


class GreenCheck(unittest.TestCase):
    def test_unsigned_and_center(self):
        image = np.full((384, 512, 3), [254, 210, 202], np.uint8)
        self.assertTrue((patches(image) == 0).all())
        image[96:288, 128:384, :] = [15, 235, 215]
        np.testing.assert_array_equal(patches(image), [0.25, 1.0, 0.0, 0.0, 0.25, 1.0])

    def test_opening_and_channels(self):
        t = np.arange(2, 18002, 8)
        scores = np.zeros((len(t), 6))
        scores[0, :2] = 0.02
        scores[105, :2] = 0.023
        scores[-12, 0] = 0.029
        a = summarize(t, scores)
        g = [
            x
            for x in a
            if x["area"] == "all" and x["band"] == "green" and x["period"] == "later"
        ]
        self.assertEqual([x["hits"] for x in g], [2, 1, 0])
        self.assertEqual(g[0]["at"], t[-12])
        with self.assertRaises(ValueError):
            summarize(t[::-1], scores)


class ColorReport(unittest.TestCase):
    def test_viewable_slots_in_both_trials(self):
        from phase45.chroma_report import combine
        from phase45.chroma import count, visible, TRANSFER
        import pandas as pd

        rows = []
        for name, length, methods in (("long", 1800, "wcd"), ("mix", 900, "cx")):
            grid = np.array([i for i in range(2, 32 * count(length), 8) if visible(i)])
            measures = summarize(grid, np.zeros((len(grid), 6)))
            for method in methods:
                for who in TRANSFER:
                    rows.extend(
                        dict(trial=name, arm=method, key=who, **x) for x in measures
                    )
        inputs = pd.DataFrame(rows)
        out = list(combine(inputs))
        self.assertEqual(len(out), 5 * 3 * 3 * 3 * 2)
        inputs.at[0, "at"] = 79
        with self.assertRaises(ValueError):
            list(combine(inputs))
