import unittest

import pandas as pd

from select_report import (
    ARMS,
    COLUMNS,
    LABELS,
    TRAJECTORIES,
    check_runs,
    seams,
    spatial,
)


class SelectTests(unittest.TestCase):
    def test_display_seams(self):
        def change(t):
            if (t + 89) % 25 == 24:
                return None
            return {
                "t": t,
                "change": float(t % 32 == 0) + 1,
                "dt": 1 + int((t + 88) % 25 == 24),
                "pair": "a",
                "arm": "bounded",
            }

        data = pd.DataFrame([r for t in range(1, 160) if (r := change(t)) is not None])
        self.assertEqual(seams(data).excess.tolist(), [1.0, 1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            seams(data[data.t != 32])

    def test_protocol_and_norm(self):
        rows = []
        for panel, pairs in [
            ("pulse", TRAJECTORIES),
            (
                "restart",
                [f"{p}-{s}" for p in ("call02", "call07") for s in (0, 6, 16, 24)],
            ),
        ]:
            for pair in pairs:
                for i in range(4 if pair.endswith("-0") else 5):
                    for arm in ARMS:
                        dual = arm in ("restore", "uniform", "selective") and i == 0
                        rows.append(
                            {
                                "panel": panel,
                                "pair": pair,
                                "arm": arm,
                                "i": i,
                                "ms": 550,
                                "passes": 1 + int(dual),
                                "digest": str(i),
                                "weights": [0.25] if i == 0 and arm != "joint" else [],
                                "norm_error": 0.0,
                            }
                        )
        data = pd.DataFrame(rows)
        check_runs(data)
        bad = data.copy()
        bad.loc[(bad.arm == "uniform") & (bad.i == 0), "norm_error"] = 0.05
        with self.assertRaises(ValueError):
            check_runs(bad)
        bad = data.copy()
        bad.loc[(bad.arm == "selective") & (bad.i == 0), "digest"] = "changed"
        with self.assertRaises(ValueError):
            check_runs(bad)

    def test_incomplete(self):
        d = pd.DataFrame(
            [
                {
                    "pair": p,
                    "arm": arm,
                    "tick": tick,
                    "block": i,
                    **dict.fromkeys(COLUMNS, 0.0),
                }
                for p in TRAJECTORIES
                for arm in LABELS
                for i in range(5)
                for tick in range(32)
            ]
        )
        self.assertEqual(len(spatial(d)), 120)
        with self.assertRaises(ValueError):
            spatial(d.iloc[1:])
        d.loc[(d.arm == "restore") & (d.block == 2), "mae"] = 1.0
        with self.assertRaises(ValueError):
            spatial(d)
