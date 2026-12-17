import unittest

import numpy as np

from phase45 import cut_view


class CutView(unittest.TestCase):
    def test_mask(self):
        record = dict(
            marker_ms=1000,
            delay_ms=40,
            cut_ms=160,
            cut_error_ms=0,
            mute_dispatch_ms=0,
            stale_video_ms=440,
            idle_ms=500,
            residual_peak=0,
            packets=[[0, 25, 0, 0], [25, 16, 30720, 24000], [41, 16, 0, 40800]],
        )
        wave = np.zeros(56200)
        sections = cut_view.windows(record, 59, wave)
        self.assertEqual(len(sections["prior"]), 11)
        np.testing.assert_array_equal(sections["stale"], np.arange(30, 41))
        self.assertEqual(len(sections["idle"]), 10)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            cut_view.windows({**record, "idle_ms": 470}, 59, wave)
        wave[28800] = 1
        with self.assertRaisesRegex(ValueError, "residual"):
            cut_view.windows(record, 59, wave)

    def test_missing(self):
        self.assertIsNone(cut_view.summary([])["excursion"])
        self.assertIsNone(cut_view.summary([0.2, np.nan, 0.3])["change"])
        r = cut_view.summary([0.09, 0.09, 0.21])
        self.assertEqual(r["open_ms"], 40)
        self.assertEqual(r["excursion"], 1)
        self.assertEqual(r["strong"], 1)
