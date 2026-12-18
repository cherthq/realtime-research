"""Reject invalid timing comparisons before publishing a table."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from phase45 import film_report as report
from phase45.continuous import starts


class FilmTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = [
            dict(
                start=t,
                take=min(25 if not t else 32, 2001 - t),
                ms=1200,
                front=650,
                back=550,
                until_pipe=1.21 * (i + 1),
                sha=str(t),
                state=[i, t],
            )
            for i, t in enumerate(starts(2001))
        ]
        k = len(self.data)
        self.doc = dict(
            method="fast",
            seed=42,
            image="image",
            wave="source",
            geometry="512x384",
            frames=2001,
            blocks=k,
            clock=80,
            active=1.2 * k,
            p50=1200,
            p95=1200,
            first_rgb=1.21,
            fps=2001 / 80,
            load=0.01,
            peak=1000,
            exact=None,
            sha=hashlib.sha256(
                "".join(d["sha"] for d in self.data).encode()
            ).hexdigest(),
        )

    def put(self, name, doc):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        (folder / "protocol.json").write_text('{"frames":2001}')
        (folder / "complete.json").write_text(json.dumps(doc))
        (folder / "stream.jsonl").write_text("\n".join(map(json.dumps, self.data)))

    def test_compare_other_clock_without_pooling(self):
        self.put("original", self.doc)
        self.put("other", dict(self.doc, exact=len(self.data), compare="original"))
        self.assertEqual(len(report.movies(self.root, ["other"])), 1)
        with self.assertRaisesRegex(ValueError, "paced"):
            list(report.pacing(self.root, ["original"], ["other"]))
        self.data[-1]["state"] = ["changed"]
        self.put("original", self.doc)
        with self.assertRaisesRegex(ValueError, "exact"):
            report.movies(self.root, ["other"])

    def test_late_first_half_at_faster_than_realtime(self):
        x = report.service(self.doc, self.data)
        self.assertEqual(x["block_late"], 0)
        self.assertEqual(x["front_late"], 60)
        self.assertEqual(x["back_late"], 0)
        self.assertEqual(x["chert_rate"], 2001 / 80)
        self.assertNotIn("vendor_gen_rate", x)

    def test_unheard_last_packet_is_not_discarded(self):
        self.data[-1]["take"] -= 1
        with self.assertRaisesRegex(ValueError, "skipped"):
            report.service(self.doc, self.data)

    def test_release_clock_keeps_first_epoch(self):
        for j, row in enumerate(self.data[3:]):
            row["slot"] = 3.75 + 1.28 * j
            row["begin"] = row["slot"] + 0.002
            row["until_pipe"] = row["slot"] + 1.273
        self.doc.update(realtime_slots=True, clock=81, fps=2001 / 81)
        x = report.service(self.doc, self.data)
        self.assertNotIn("chert_rate", x)
        self.assertEqual(x["slot_late"], 0)
        self.assertAlmostEqual(x["min_slack_ms"], 7)
        self.data[-1]["until_pipe"] += 0.010
        x = report.service(self.doc, self.data)
        self.assertEqual(x["slot_late"], 1)
        self.data[-1]["slot"] += 0.001
        with self.assertRaisesRegex(ValueError, "clock"):
            report.service(self.doc, self.data)

    def test_disallow_unqualified_rate(self):
        import pandas as pd
        from phase45.checks import clocks

        d = pd.DataFrame(
            [dict(job="test", sw_us=1, hw_us=0, clock_ok=False, chert_rate=30)]
        )
        with self.assertRaisesRegex(ValueError, "thermally invalid"):
            clocks(d)
        clocks(d.drop(columns="chert_rate"))
        d["clock_ok"] = True
        with self.assertRaisesRegex(ValueError, "Unqualified"):
            clocks(d)

    def test_rejected_movies_cannot_enter_timing(self):
        self.put("hot", dict(self.doc, thermal={"SW": 9, "HW": 0}))
        folder = self.root / "hot"
        with self.assertRaisesRegex(ValueError, "thermal"):
            report.movies(self.root, ["hot"])
        (folder / "complete.json").rename(folder / "rejected.json")
        (row,) = report.movies(self.root, ["hot"])
        self.assertFalse(row["clock_ok"])
        self.assertEqual(row["sw_us"], 9)
        self.assertNotIn("chert_rate", row)
        self.assertNotIn("front_late", row)
        self.put("hot", self.doc)
        with self.assertRaisesRegex(ValueError, "one movie"):
            report.movies(self.root, ["hot"])

    def test_changed_history_after_matching_frames(self):
        self.put("control", dict(self.doc, method="native"))
        trial = dict(self.doc, method="whole", compare="control", exact=len(self.data))
        self.put("fast", trial)
        self.assertEqual(len(report.movies(self.root, ["fast", "control"])), 2)
        self.data[30]["state"][0] += 1
        self.put("fast", trial)
        with self.assertRaisesRegex(ValueError, "continuous exact"):
            report.movies(self.root, ["fast", "control"])

    def test_vendor_uses_the_same_media(self):
        self.put("fast", self.doc)
        vendor = dict(
            release="test",
            fast=False,
            cache=False,
            frames=2001,
            wave="source",
            image="image",
            seed=42,
            script_seconds=120,
            generation_seconds=50,
        )
        self.put("vendor", vendor)
        v = report.movies(self.root, ["fast", "vendor"])[1]
        self.assertEqual(v["vendor_gen_rate"], 2001 / 50)
        self.assertNotIn("chert_rate", v)
        self.put("vendor", dict(vendor, wave="other"))
        with self.assertRaisesRegex(ValueError, "Input differs"):
            report.movies(self.root, ["fast", "vendor"])

    def test_reject_inconsistent_published_clock(self):
        bad = dict(self.doc, clock=100.0)
        with self.assertRaisesRegex(ValueError, "Clock field"):
            report.service(bad, self.data)
