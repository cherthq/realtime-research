import unittest
import numpy as np

from phase45.patch_probe import counts, energies, event, prepare


class TestSpatialDiagnostic(unittest.TestCase):
    def test_local(self):
        x = np.zeros((384, 512, 3), np.uint8)
        x[64:96, 128:160, 1] = 255
        self.assertEqual(np.argwhere(event(x)).tolist(), [[2, 4]])

    def test_spatial_statistics(self):
        x = np.random.default_rng(73).normal(size=(4, 12, 16, 128))
        stats, scale = prepare(x)
        before = energies(x, x, stats) / scale
        np.testing.assert_allclose(np.median(before, axis=(1, 2, 3)), np.ones(4))
        y = x.copy()
        y[0, 2, 1] *= 20
        after = energies(y, x, stats) / scale
        np.testing.assert_array_equal(before[:, 1:], after[:, 1:])
        self.assertTrue((after[:, 0, 2, 1] > 9).all())

    def test_displacement(self):
        vis = np.zeros((4, 96, 12, 16))
        a = np.zeros((4, 4, 12, 16))
        a[:, 0, 0, 0] = 1
        b = np.zeros(a.shape[1:], bool)
        b[0, 0, 0] = True
        rows = counts([(0, vis), (25, a)], [np.zeros(vis.shape[1:], bool), b])
        self.assertEqual(sum(r["shift"] for r in rows), 0)
        self.assertEqual(sum(r["overlap"] for r in rows), 4)
