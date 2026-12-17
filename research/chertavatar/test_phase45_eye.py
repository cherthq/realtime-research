"""Aperture readout checks without models, video or a GPU."""

import unittest
import numpy as np

from phase45.eye_fit import predict, scores
from phase45.eye_readout import bounds, checked_box


class EyeReadout(unittest.TestCase):
    def test_box(self):
        a, b = bounds((256, 192, 80), 96, 128)
        self.assertLess(a.start, 48)
        self.assertGreater(a.stop, 48)
        self.assertLess(b.start, 57)
        self.assertGreater(b.stop, 71)
        with self.assertRaises(ValueError):
            bounds((250, 125, 67), 200, 127)

    def test_reject_mouth_as_eye_band(self):
        eye, lip = (244, 163, 67), (240, 208, 47)
        self.assertEqual(checked_box(eye, lip), eye)
        for a, b in ((lip, lip), (lip, eye), (eye, eye), ((252, 202, 80), lip)):
            with self.assertRaises(ValueError):
                checked_box(a, b)

    def test_train_only_uses_reference_labels(self):
        p = np.linspace(0.05, 0.25, 160)
        x = np.stack([p, 0.6 * p], axis=1)
        y = np.linspace(0.08, 0.2, 39)
        observed = np.stack([y, 0.6 * y], axis=1)
        estimate, scale = predict(x, observed, np.stack([2 * p, p], axis=1))
        self.assertAlmostEqual(scale[0] / scale[1], 2.0)
        self.assertGreater(np.corrcoef(y, estimate)[0, 1], 0.9999)
        self.assertLess(np.abs(y / scale[1] - estimate).max(), 0.01)
        x[:30] = np.nan
        with self.assertRaises(ValueError):
            predict(observed, x, observed)

    def test_short_and_long_not_confused(self):
        y = np.ones(100)
        y[1:6] = 0.2
        y[10:20] = 0.5
        z = scores(y, y)
        self.assertEqual(z["true"], 15)
        self.assertEqual(z["sustained_hits"], 10)
        self.assertEqual(z["eligible"], 1)
        self.assertEqual(scores(y, np.roll(y, 25))["eligible"], 0)
        partial = y.copy()
        partial[-10:] = np.nan
        self.assertEqual(scores(partial, y)["eligible"], 0)
