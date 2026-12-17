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
