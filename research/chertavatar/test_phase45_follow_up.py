import unittest

import pandas as pd

from phase45.cut_clock import summarize
from phase45.design import TRANSFER
from phase45.repair import CUTS, FUTURES, TRIALS


class SecondHalf(unittest.TestCase):
    def test_keep_unmatched_misses(self):
        data = pd.DataFrame(
            dict(
                id=f"{p}-{j}",
                cut=t,
                future=k,
                mode=m,
                portrait=p,
                one_total=501,
                three_total=480,
                one_packet=500,
                three_packet=479,
                one_repair=1,
                three_repair=1,
            )
            for p in TRANSFER
            for j in range(4)
            for t in CUTS
            for k in FUTURES
            for m in TRIALS["back"]
        )
        data.loc[0, "one_total"] = 680
        data.loc[1, "three_total"] = 641
        trial = pd.DataFrame(summarize(data))
        self.assertEqual(trial.one_miss.sum(), 1)
        self.assertEqual(trial.three_miss.sum(), 1)
        self.assertTrue(trial.delta.eq(-21).all())
        with self.assertRaises(ValueError):
            list(summarize(data.iloc[:-1]))
