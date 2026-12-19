"""Boundary cases for two estimates of silent articulation."""

import unittest
import numpy as np

from phase45.pause_grid import interior, motion

try:
    import pandas as pd
except ImportError:
    pd = None


class Silence(unittest.TestCase):
    def test_do_not_cross_the_onset(self):
        x = np.full(768, -180.0)
        x[160:240] = -30
        x[400:560] = -20
        gate = interior(x)
        self.assertEqual(np.flatnonzero(gate)[[0, -1]].tolist(), [8, 759])
        self.assertFalse(gate[152:248].any())
        y = np.r_[np.zeros(160), np.ones(240), np.zeros(368)]
        result = motion(y, gate, x >= -36)
        self.assertEqual(result["pause_mean4"], 0)
        self.assertEqual(result["voice_mean4"], 0)
        self.assertEqual(result["pause_ms8"], 144 * 40)
        self.assertEqual(result["voice_pairs4"], 80 + 160 - 8)
        with self.assertRaises(ValueError):
            motion(y, gate, gate)


@unittest.skipIf(pd is None, "Analysis needs pandas")
class Repeat(unittest.TestCase):
    def test_cluster_and_direction(self):
        from phase45.size_check import effect, TRANSFER, SEEDS

        index = pd.MultiIndex.from_product(
            [TRANSFER, SEEDS], names=["portrait", "seed"]
        )
        values = pd.DataFrame(dict(split4=1.0, wide4=0.8), index=index)
        row = effect("display", "net8", values, True)
        self.assertTrue(row["consistent"])
        self.assertAlmostEqual(row["estimate"], 0.8)
        values.loc[(slice(None), SEEDS[-1]), "wide4"] = 1.05
        self.assertFalse(effect("display", "net8", values, True)["consistent"])
        values.iloc[0, 1] = np.nan
        self.assertEqual(effect("face", "low_lid", values, False)["portraits"], 7)

    def test_distinguish_size_and_sound(self):
        from phase45.size_repeat import settings, PCM, TRANSFER, SEEDS

        spec = dict(
            pcm=PCM,
            seed=SEEDS[0],
            width=640,
            height=480,
            steps=4,
            look=7,
            modes="fast",
            blocks=24,
            portraits=",".join(TRANSFER),
            mixed=True,
            save=True,
            trim=True,
            defer=True,
            packed=True,
            warm_extents=True,
            stage_rgb=True,
            serial=True,
            calibrated=False,
            motion=False,
            bare=False,
            drop=[],
            reuse=None,
            stock_cache=False,
        )
        settings(spec, 1)
        for field, value in (
            ("pcm", "unmatched"),
            ("width", 512),
            ("look", 0),
            ("trim", False),
            ("steps", 2),
        ):
            with self.assertRaises(ValueError):
                settings({**spec, field: value}, 1)
