import unittest
from itertools import product

import pandas as pd

from auto_effects import FACTORS, effects


class NoiseTest(unittest.TestCase):
    def test_orthogonal(self):
        df = pd.DataFrame(list(product([0, 1], repeat=4)), columns=FACTORS)
        df["portrait"] = "dummy"
        df["shift"] = 9
        df["score"] = 3.0 * (df.warm * 2 - 1) + 4.0 * (df.previous * 2 - 1) * (
            df.lead * 2 - 1
        )
        table = effects(df, "score").set_index("term")
        self.assertAlmostEqual(table.loc["warm", "share"], 36)
        self.assertAlmostEqual(table.loc["lead*previous", "share"], 64)
        self.assertAlmostEqual(table.loc["previous", "avg"], 8)
        self.assertAlmostEqual(table.loc["previous", "signed"], 0)


if __name__ == "__main__":
    unittest.main()
