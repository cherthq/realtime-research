import unittest

import numpy as np

from phase45.public_color import channels, compare
from phase45.public_region import properties


class ExposureSensitivity(unittest.TestCase):
    def test_opposing_casts_cancel_in_global_but_not_spatial_spread(self):
        uniform = np.full((256, 3), 100, dtype=np.uint8)
        mixed = uniform.copy()
        mixed[::2] = [140, 80, 80]
        mixed[1::2] = [60, 120, 120]
        first, second = properties(uniform), properties(mixed)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[4:], second[4:])
        self.assertEqual(first[3], 0)
        self.assertGreater(second[3], 25)
        self.assertEqual(properties(np.full_like(uniform, 230))[1], 1)

    def test_washout_clipping_and_cast_are_separate(self):
        def rgb(*vals):
            return channels(
                np.broadcast_to(np.array(vals, dtype=np.uint8), (35, 35, 3))
            )

        x = rgb(100, 100, 100)
        same = compare(np.stack([x] * 6), x)
        self.assertEqual(same["away_max"], 0)
        out = compare(
            np.stack(
                [
                    x,
                    rgb(165, 165, 165),
                    rgb(255, 255, 255),
                    rgb(200, 50, 50),
                    rgb(0, 0, 0),
                ]
            ),
            x,
        )
        self.assertEqual(out["below_half"], 1)
        self.assertEqual(out["above_150"], 2)
        self.assertEqual(out["pale"], 1)
        self.assertEqual(out["hot"], 1)
        self.assertEqual(out["color_20"], 1)
        with self.assertRaisesRegex(ValueError, "Invalid opening"):
            compare(x[None], rgb(0, 0, 0))
