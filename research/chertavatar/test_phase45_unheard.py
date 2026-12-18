import unittest

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

from phase45.unheard import CUTS, FS, audible, audio_at, entry


class Clip(unittest.TestCase):
    def test_cuts(self):
        x = np.ones(48 * FS, dtype=np.int16)
        o = audio_at(x, 3)
        self.assertEqual(np.count_nonzero(o), 26 * FS)
        for ms in CUTS:
            y = audible(o, ms)
            end = 16 * FS + ms * 48
            np.testing.assert_equal(y[:end], o[:end])
            self.assertFalse(np.any(y[end:]))
            self.assertTrue(np.all(o[end:] == 1))
        self.assertRaises(ValueError, audible, np.zeros_like(o), 305)
        self.assertRaises(ValueError, audio_at, x.astype("f"), 0)

    def test_first_half_and_visual(self):
        x = audio_at(np.ones(48 * FS, dtype=np.int16), 19)
        h = (0, 0, object(), x[: 32 * FS], object(), (object(), object()), object())
        self.assertIs(h, entry(h, "full", 0, x, None))
        y = entry(h, "pcm", 305, x, None)
        self.assertIs(h[5][0], y[5][0])
        self.assertIs(h[5][1], y[5][1])
        self.assertIs(h[6], y[6])
        self.assertEqual(np.count_nonzero(y[3]), 16 * FS + 305 * 48)
        self.assertTrue(h[3].all())


@unittest.skipIf(pd is None, "Requires pandas")
class Analysis(unittest.TestCase):
    def test_midpoints(self):
        from phase45.unheard_report import tail

        x = np.arange(16.0)[:, None]
        self.assertEqual([tail(x, t)[0] for t in CUTS], [13, 8, 4])
        self.assertEqual(tail(x, 485), (4, 4, 3))
        x[-2:] = np.nan
        self.assertTrue(np.isnan(tail(x, 485)[2]))

    def test_no_unpaired_grace(self):
        from phase45.unheard_report import decision

        df = pd.DataFrame(
            [
                dict(
                    trial="test",
                    mirror=v,
                    n=8,
                    metric=k,
                    paired=(0 if k == "open_ms" else 0.82),
                    high=0.97,
                    minimum=1,
                    new_miss=0,
                )
                for v in (0, 1)
                for k in ("mae", "head", "change", "mouth", "open_ms")
            ]
        )
        self.assertTrue(decision(df)["test"])
        for k, v in (
            ("n", 2),
            ("new_miss", 1),
            ("minimum", 0.94),
            ("high", 1.01),
            ("paired", 0.92),
        ):
            t = df.copy()
            t[k] = t[k].astype(float)
            t.loc[0, k] = v
            self.assertFalse(decision(t)["test"])

    def test_healthy_motion_and_sham(self):
        from phase45.init_report import select

        rows = [
            dict(
                mode=s,
                boundary=start,
                blocks=b,
                arm=arm,
                mae50=0.5,
                matched=b if arm == "plain" else 0,
                black_ticks=0,
                dark_ticks=int(start == 104 and arm in ("plain", "stripe50")),
                repeated_pairs=0,
                jump_ticks=0,
                weight=i,
            )
            for s in ("fast", "whole")
            for start, b in ((4, 6), (56, 11), (104, 12))
            for i, arm in enumerate(
                ("plain", "weak", "stripe50", "stripe100", "center50", "center100")
            )
        ]
        df = pd.DataFrame(rows)
        self.assertEqual(select(df)[1], "center50")
        df.loc[(df.arm == "center50") & (df.boundary == 4), "mae50"] = 0.4
        self.assertIsNone(select(df)[1])
        self.assertRaises(ValueError, select, df.iloc[:-1])
