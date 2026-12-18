import unittest

import numpy as np
import pandas as pd

from phase45.long_compare import LAGS, MATCH, PANEL, estimates, layout


class LongTransfers(unittest.TestCase):
    def controls(self):
        return pd.DataFrame(
            dict(
                base=layout(a, key)[0],
                arm=layout(b, key)[0],
                key=key,
                lag=lag,
                a=2.0,
                b=1.5,
                ratio=0.75,
                paired=80,
                bright=90,
                possible=100,
            )
            for key, _, _ in PANEL
            for a, b in MATCH
            for lag in LAGS
        )

    def test_pairing_envelope(self):
        df = estimates(self.controls())
        self.assertEqual(len(df), 9)
        self.assertTrue(df.n.eq(8).all())
        np.testing.assert_allclose(df.ratio, 0.75)
        np.testing.assert_allclose(df.min_coverage, 8 / 9)
        self.assertTrue(df.allowed.eq(0).all())
        self.assertTrue(df.smaller.eq(8).all())
        self.assertEqual(layout("c", "call01"), ("longc01", "movev01", "mirror10"))

    def test_reject_incomplete_or_mixed(self):
        rows = self.controls()
        with self.assertRaises(ValueError):
            estimates(rows.iloc[1:])
        for col, value in (
            ("arm", "longc09"),
            ("a", 1.7),
            ("paired", 91),
            ("key", "call07"),
        ):
            df = rows.copy()
            df.loc[0, col] = value
            with self.assertRaises(ValueError):
                estimates(df)

    def test_same_history_can_change_summary(self):
        rows = self.controls()
        m = rows.key.isin([p[0] for p in PANEL[:4]])
        rows.loc[m, "b"] = 8 / 3
        rows.loc[m, "ratio"] = 4 / 3
        result = estimates(rows)
        np.testing.assert_allclose(result.ratio, 1.0)
        np.testing.assert_allclose(result.low, 0.75)
        np.testing.assert_allclose(result.high, 4 / 3)
        self.assertTrue(result.allowed.eq(0).all())
