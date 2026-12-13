"""Regression checks for the published study. Python 3.11+, no GPU or downloads."""

import json
import unittest

import report


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = report.results(report.EVIDENCE)

    def test_transfer(self):
        t = self.tables["transfer"]
        self.assertEqual(
            [t[k]["median_abs_ms"] for k in ("joint", "prior", "restart", "both")],
            [260, 60, 260, 100],
        )
        self.assertEqual(t["prior"]["improved"], 7)
        self.assertEqual(t["prior"]["range_losses"], 2)
        self.assertEqual(t["prior"]["jumps"], 3)
        self.assertEqual(t["volume"]["improved"], 2)
        cases = json.loads(
            (report.EVIDENCE.parent / "replay" / "cases.json").read_text()
        )
        self.assertEqual(len({d["pcm_sha"] for d in cases}), 4)
        self.assertEqual(len({d["who"] for d in cases}), 2)
        rows = report.load(report.EVIDENCE, "transfer")
        for r in rows:
            self.assertEqual(
                int(r["unflagged"]), int(not cases[int(r["pair"])]["warnings"])
            )
        self.assertEqual(
            sorted(
                int(r["shift_ms"])
                for r in rows
                if r["method"] == "prior" and r["unflagged"] == "1"
            ),
            [40, 40],
        )

    def test_invalid_pairing(self):
        row = {"method": "a", "id": "0"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report.paired([row, row], "id", 1, ["a"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.paired([row], "id", 2, ["a"])

    def test_motion(self):
        m = self.tables["motion"]
        self.assertEqual(m["joint"]["block_ms"], [539.05, 545.5])
        self.assertEqual(m["strict"]["already_open"], 4)
        self.assertLess(m["strict"]["body"], m["joint"]["body"])

    def test_drift(self):
        d = self.tables["drift"]
        self.assertEqual(d["two"]["block_ms"], [540.89, 562.15])
        self.assertEqual(d["four"]["block_ms"], [877.68, 895.66])
        self.assertTrue(all(row["silent_valid"] == 320 for row in d.values()))
        self.assertLess(d["anchor"]["worst_luma"], d["mixed"]["worst_luma"])
        self.assertGreater(d["anchor"]["worst_rgb"], d["mixed"]["worst_rgb"])

    def test_pilot(self):
        p = self.tables["pilot"]
        self.assertEqual(p["base"]["eligible"], 107)
        self.assertEqual(p["cue0"]["false_open"], 40)
        self.assertEqual(p["gate_rms"]["false_open"], 10)
        self.assertEqual(p["gate_rms"], p["gate_cue0"])
        self.assertAlmostEqual(
            self.tables["activity"]["cue0"]["balanced_accuracy"], 0.91675
        )


if __name__ == "__main__":
    unittest.main()
