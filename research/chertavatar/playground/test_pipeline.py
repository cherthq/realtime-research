import threading
import unittest

from pipeline import overlap, pipeline


class PipelineTests(unittest.TestCase):
    def test_overlap_in_order_and_drain(self):
        processing = threading.Event()
        rendering = threading.Event()
        owner = threading.get_ident()
        results = []

        def render():
            yield (0,)
            self.assertTrue(processing.wait(2))
            self.assertEqual(owner, threading.get_ident())
            rendering.set()
            yield (1,)
            self.assertEqual(results, [0])
            yield (2,)

        def finish(i):
            self.assertNotEqual(owner, threading.get_ident())
            if i == 0:
                processing.set()
                self.assertTrue(rendering.wait(2))
            results.append(i)

        pipeline(render(), finish)
        self.assertEqual(results, [0, 1, 2])

    def test_cpu_failure_propagates(self):
        def fail(i):
            raise RuntimeError("scoring failed")

        for count in (1, 4):
            with self.assertRaisesRegex(RuntimeError, "scoring failed"):
                pipeline(((i,) for i in range(count)), fail)

    def test_overlap_excludes_idle_time_and_last_stage(self):
        blocks = [
            {"renderStartMs": 0, "ms": 500, "cpuStartMs": 502, "cpuMs": 100},
            {"renderStartMs": 525, "ms": 500, "cpuStartMs": 1030, "cpuMs": 80},
            {"renderStartMs": 1400, "ms": 500, "cpuStartMs": 1900, "cpuMs": 75},
        ]
        self.assertEqual(overlap(blocks), (77, 180))
        self.assertEqual(overlap(blocks[:1]), (0, 0))
