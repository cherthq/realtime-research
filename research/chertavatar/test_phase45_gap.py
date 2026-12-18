import unittest

import numpy as np

from phase45.gap_probe import estimate, features, score, enough, rank


class ApertureCheck(unittest.TestCase):
    def test_linear_and_quadratic_read_unseen_frame(self):
        rng = np.random.default_rng(45)
        matrix = rng.normal(size=(128, 4))
        query = rng.normal(size=(40, 4))
        y = 0.06 + matrix[:, 0] * 0.018
        for quadratic in (False, True):
            out = estimate(matrix, y, query, quadratic)
            self.assertGreater(np.corrcoef(query[:, 0], out)[0, 1], 0.94)
            shifted = estimate(matrix + 8, y, query + 8, quadratic)
            np.testing.assert_allclose(out, shifted, atol=1e-7)
            extra = estimate(matrix, y, np.vstack([query, np.full(4, 80.0)]), quadratic)
            np.testing.assert_allclose(out, extra[:-1], atol=1e-7)
        y[:50] = np.nan
        with self.assertRaises(ValueError):
            estimate(matrix, y, query)

    def test_six_pools_and_no_negative_substitution(self):
        x = np.arange(600, dtype=np.float32).reshape(2, 4, 5, 15)
        p = features(x, True)
        self.assertEqual(p.shape, (2, 48))
        np.testing.assert_allclose(p[:, :4], x[:, :, :3, :5].mean((2, 3)))
        y = np.full(40, 0.08)
        y[20:] = 0.1
        z = y.copy()
        one = score(y, z, np.ones(40, bool))
        self.assertTrue(enough(one))
        self.assertEqual(one["pos"], 20)
        y[-6:] = np.nan
        two = score(y, z, np.ones(40, bool))
        self.assertFalse(enough(two))
        self.assertEqual(two["pos"], 14)
        self.assertEqual(two["valid"], 34)
        with self.assertRaises(ValueError):
            list(rank([]))
