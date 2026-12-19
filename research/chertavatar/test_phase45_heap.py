"""Worker-only collection controls and overlap checks."""

import gc
import sys
import unittest

from phase45.heap_observer import capture


class Trial(unittest.TestCase):
    def test_restore(self):
        import time

        initial = list(gc.callbacks)
        for policy in ("observe", "sweep", "freeze"):
            with self.assertRaisesRegex(ValueError, "forced"):
                with capture(policy, None) as events:
                    self.assertTrue(gc.isenabled())
                    self.assertEqual(gc.get_freeze_count() > 0, policy == "freeze")
                    events.open(0, time.perf_counter())
                    gc.collect(2)
                    self.assertEqual(len([x for x in events.events if x[0] == 2]), 1)
                    raise ValueError("forced")
            self.assertListEqual(initial, gc.callbacks)
            self.assertTrue(gc.isenabled())
            self.assertEqual(gc.get_freeze_count(), 0)

    @unittest.skipUnless(sys.platform == "linux", "Worker RSS on Linux")
    def test_record(self):
        import time

        seen = []
        with capture("observe", lambda name, row: seen.append(row)) as events:
            events.open(0, time.perf_counter())
            gc.collect(2)
            events.close(4)
        (row,) = seen
        self.assertEqual(row["counts"][2], 1)
        self.assertGreater(row["totals"][2], 0.0)
        self.assertGreater(row["rss"], 1)


class Overlap(unittest.TestCase):
    def test_partial(self):
        import json
        import pandas as pd
        from phase45.heap_report import annotate

        reports = []
        for i in range(16):
            reports.append(
                dict(
                    trial=i,
                    policy="observe",
                    startup=0,
                    locked=0,
                    young=0,
                    middle=0,
                    full=1,
                    young_ms=0,
                    middle_ms=0,
                    full_ms=100,
                    rss=10,
                    active=1,
                    spans=json.dumps([[2, 475, 100]]),
                )
            )
        rows = pd.DataFrame(
            [
                dict(trial=0, part="front", i=0, release=0, queue=0, service=543),
                dict(trial=0, part="whole", i=0, release=0, queue=550, service=470),
                dict(trial=0, part="back", i=6, release=16000, queue=0, service=301),
            ]
        )
        stats = pd.DataFrame(reports)
        x = annotate(rows, stats)
        self.assertEqual(x.overlap.tolist(), [68, 25, 0])
        self.assertEqual(x.spike.tolist(), [True, False, False])
        self.assertEqual(x.after.tolist(), [True, True, False])
        with self.assertRaises(ValueError):
            annotate(rows, stats.assign(full=2))

    def test_no_forced_win(self):
        from phase45.heap_report import gate

        ref = dict(
            policy="observe",
            spikes=5,
            matched=2,
            host_growth=0,
            live_growth=0,
            peak_mib=72400,
        )
        self.assertEqual(gate(ref, None), "stop")
        ref["matched"] += 1
        self.assertEqual(gate(ref, None), "explore")
        d = dict(ref, policy="sweep", late=1, overlaps=0)
        self.assertEqual(gate(d, ref), "stop")
        self.assertEqual(gate(dict(d, overlaps=1), ref), "freeze")
        self.assertEqual(gate(dict(d, late=0), ref), "confirm")
        self.assertEqual(gate(dict(d, late=0, host_growth=257), ref), "stop")
