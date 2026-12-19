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
