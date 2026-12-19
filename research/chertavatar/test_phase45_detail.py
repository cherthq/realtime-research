"""Basic checks on the raster comparison."""

import unittest
import numpy as np
from phase45.detail import ITEMS, TRANSFER, scale


class SizeCheck(unittest.TestCase):
    def test_scale(self):
        try:
            import PIL

            del PIL
        except ImportError:
            self.skipTest("Pillow missing")
        y = np.full((1, 480, 640, 3), 18, np.uint8)
        self.assertIs(y, scale(y, 640))
        ans = scale(y, 512)
        self.assertEqual(ans.shape, (1, 384, 512, 3))
        self.assertTrue(np.array_equal(scale(ans, 640), y))
        with self.assertRaises(ValueError):
            scale(y[:, :320], 512)

    def test_metrics(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas missing")
        from phase45.detail_report import summarize, decide

        d = pd.DataFrame(
            [
                dict(
                    key=p,
                    arm=c,
                    similarity=0.69,
                    image512=50 + 2 * (c == "large"),
                    image640=49 + 2 * (c == "large"),
                    net8=1.0,
                    net32=1.0,
                    net64=1.0,
                    coverage_normal=1.0,
                    coverage_mirror=1.0,
                    below70_400_normal=0,
                    below70_400_mirror=0,
                    idle_open_ms_normal=0,
                    idle_open_ms_mirror=0,
                    all_abs=35,
                    all_span=240,
                    segments_abs=50,
                    segments_span=240,
                    all_distance=8.1,
                    segments_distance=7.9,
                )
                for c in ITEMS
                for p in TRANSFER
            ]
        )

        def passed():
            return all(x["eligible"] for x in decide(d, pd.DataFrame(summarize(d))))

        self.assertTrue(passed())
        d.loc[d.arm.eq("large"), "net32"] = 0.90
        self.assertFalse(passed())
        d.loc[d.arm.eq("large"), "net32"] = 1.0
        d.loc[d.arm.eq("large"), "below70_400_mirror"] = 400
        self.assertFalse(passed())
        with self.assertRaises(ValueError):
            list(summarize(d.iloc[:-1]))
