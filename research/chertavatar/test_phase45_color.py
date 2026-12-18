import unittest

import numpy as np

from phase45.public_color import channels, compare


class ExposureSensitivity(unittest.TestCase):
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
