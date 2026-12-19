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
