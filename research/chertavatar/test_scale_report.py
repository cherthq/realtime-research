"""Regression checks for matched timing and long replay measurements."""

import json
import tempfile
import unittest
from pathlib import Path

from scale_report import cycles, times


class ScaleTests(unittest.TestCase):
    def test_cycles_rejects_skipped_sample(self):
        with self.assertRaises(ValueError):
            cycles([{"i": 0, "j": 0}] * 3840)

    def test_silence_does_not_move_reference(self):
        samples = []
        for i in range(480):
            for j in range(8):
                quiet = 200 <= i < 250
                samples.append(
                    {
                        "i": i,
                        "j": j,
                        "y": 60 if quiet else 94,
                        "shirt": [8, 4, 3] if quiet else [4, 1, 3],
                        "gap": 0.09 if quiet else 0,
                        "head": 0.1,
                        "torso": 0.1,
                        "edge": 101,
                        "corr": 0.94,
                    }
                )
        df = cycles(samples)
        self.assertEqual(len(df), 96)
        self.assertEqual(df.iloc[40].seconds, 256)
        self.assertEqual(df.iloc[40].luma, -34)
        self.assertEqual(df.iloc[40].rgb, 5)
        self.assertEqual(df.iloc[41:49].opened.sum(), 320)
        self.assertEqual(df.iloc[50].luma, 0)

    def test_deadlines_and_missing_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "protocol.json").write_text(json.dumps({"n": 20, "width": 640}))
            rows = [
                {
                    "i": i,
                    "arm": arm,
                    "ms": 1281 if i == 0 and arm == "bounded" else 1280,
                    "free_mib": 4000,
                    "peak_mib": 46000,
                    "weights": [],
                }
                for i in range(20)
                for arm in ("bounded", "joint")
            ]
            path = root / "blocks.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            data = times(root)
            self.assertEqual(data.misses.tolist(), [0, 1])
            self.assertEqual(data.paired_ready.tolist(), [1280, 1281])
            rows[0] = rows[2]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ValueError):
                times(root)
