"""Check the clock, enrollment and intentionally adverse examples."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase45 import alignment_report as report
from phase45.timing import shift_packet_inputs


class ShiftTest(unittest.TestCase):
    def test_only_two_encodings(self):
        engine = SimpleNamespace(audio_path=lambda x, fn: fn(x))
        old = engine.audio_path
        with patch("phase45.timing.align", lambda x, d: x + d):
            with shift_packet_inputs(engine, 1):
                for i in range(2):
                    self.assertEqual(engine.audio_path(i, identity), i + 1)
            self.assertIs(engine.audio_path, old)
            with self.assertRaisesRegex(ValueError, "one acoustic"):
                with shift_packet_inputs(engine, 2):
                    engine.audio_path(0, identity)
        self.assertIs(engine.audio_path, old)

    def test_paired_windows(self):
        records = []
        for name, arm in list(report.MODELS.items())[1:]:
            for key in report.intervals.TRANSFER:
                for section in ("all", "voice1", "voice2", "voice3", "voice4"):
                    for offset in [-120, 0, 120, 2920]:
                        true = -80 if name == "split" else 0
                        records.append(
                            dict(
                                key=key,
                                windows=50,
                                arm=arm,
                                section=section,
                                lag_ms=true + (offset if offset != 2920 else 0),
                                distance=8 + abs(true) / 40 + (offset != 0),
                                separation=3,
                                injected=offset,
                            )
                        )
        frame = pd.DataFrame(records)
        ls, lp = report.effects(report.local(frame))
        self.assertEqual(len(ls), 6)
        self.assertTrue(report.calibrated(ls))
        self.assertTrue(report.qualifies(lp[lp.method == "lagone"]))
        self.assertFalse(
            report.qualifies(lp[lp.panel == "voices"].query("method == 'lagone'"))
        )
        self.assertTrue(lp[lp.metric == "abs_lag"].estimate.eq(-80).all())
        frame.iloc[0, frame.columns.get_loc("distance")] = np.nan
        with self.assertRaises((ValueError, AssertionError)):
            report.local(frame)

    def test_separate_gates(self):
        q = pd.DataFrame(
            [
                dict(
                    method="lagone",
                    misses=0,
                    frozen=0,
                    dark_ticks=0,
                    black_ticks=0,
                    musiq=0,
                    **{f"ratio{k}": 1 for k in report.LAGS},
                    **{f"count{k}": 17 for k in report.LAGS},
                )
            ]
        )
        w = pd.DataFrame(dict(job=["sesplit", "selagone"], calibrated=True, scored=60))
        priv = pd.DataFrame(
            dict(method=["split", "lagone"] * 2, span=240, close=1.0, gain=1.0)
        )
        common = pd.DataFrame(
            dict(
                method="lagone",
                metric=["abs_lag", "distance"] * 2,
                estimate=[-40, 0] * 2,
                upper=0,
            )
        )
        pub = common.assign(panel=["supplement"] * 2 + ["joint"] * 2, test="selagone")

        def passed():
            return next(report.decision(q, w, pub, priv, common))["eligible"]

        self.assertTrue(passed())
        q.loc[0, "frozen"] = 1
        self.assertFalse(passed())
        q.loc[0, "frozen"] = 0
        priv.loc[0, "gain"] = -0.1
        self.assertFalse(passed())
        priv.loc[0, "gain"] = 1
        w.loc[1, "scored"] -= 1
        self.assertFalse(passed())


def identity(value):
    return value


if __name__ == "__main__":
    unittest.main()
