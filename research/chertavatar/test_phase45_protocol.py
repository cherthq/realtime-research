"""No model weights required for these paired and timing checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from phase45.arrival import Arrivals
from phase45.intervals import bootstrap, exact, read, write
from phase45.sender import Progress, attach
from phase45.sequence import FS


class Evidence(unittest.TestCase):
    def test_pairs(self):
        data = [
            {
                "job": "job",
                "key": k,
                "i": i,
                "control": "native",
                "trial": "whole",
                "steps": 4,
                "seed": 2,
                "rgb": 1,
                "cue": 1,
                "latent": 1,
                "state": 1,
                "a_ms": 2 * (301 + i),
                "b_ms": 301 + i,
            }
            for k in ["left", "right", "third", "fourth"]
            for i in range(4)
        ]
        with TemporaryDirectory() as directory:
            file = Path(directory) / "pairs.csv"
            write(file, data)
            (row,) = exact(read(file))
            with self.assertRaises(FileExistsError):
                write(file, data)
        self.assertEqual(row["paired_gain"], 2)
        self.assertEqual(row["state"], 16)
        for bad in [
            data[1:],
            [*data[1:], data[1]],
            [*data[1:], dict(data[0], a_ms=-1)],
            [*data[1:], dict(data[0], seed=3)],
        ]:
            with self.assertRaises(ValueError):
                list(exact(bad))
        data[-1]["state"] = 0
        self.assertEqual(next(exact(data))["state"], 15)

    def test_clusters(self):
        est, low, high = bootstrap([[2], [-2]])
        self.assertEqual(est[0], 0)
        self.assertEqual((low, high), ([None], [None]))
        x = np.arange(24).reshape(8, 3)
        est, low, high = bootstrap(x)
        np.testing.assert_equal(est, np.median(x, axis=0))
        np.testing.assert_equal(np.diff(low), np.ones(2))
        np.testing.assert_equal(np.diff(high), np.ones(2))
        for bad in [[[3]], [[np.nan, 4], [1, 1]], [2, 3]]:
            with self.assertRaises(ValueError):
                bootstrap(bad)


class Transport(unittest.TestCase):
    def test_packet_lifetime(self):
        y = np.arange(23 * FS, dtype=np.int16)
        for method, schedule in (
            ("burst0", [0, 0, 3, 6]),
            ("stall0", [0, 0, 0, 6]),
            ("flow0", [0, 2, 5, 6]),
            ("fixed0", [0] * 4),
        ):
            stream = Arrivals(method, 16, lambda n: y[: n * FS])
            for step, t in enumerate([0, 119.99, 239.99, 240]):
                stream.offer(step, t)
                packet = stream.packet()
                self.assertEqual(len(packet), (16 + schedule[step]) * FS)
                self.assertFalse(np.shares_memory(packet, y))
            self.assertEqual(stream.offsets, schedule)
        with self.assertRaises(ValueError):
            Arrivals("plain", 16, lambda n: y[:-1]).packet()

    def test_receipt_expiry(self):
        p = Progress()
        for t in range(4):
            self.assertIsNone(p.wait(1, 5, 1.2, 0.16))
            p.observe(t, 1 + 0.04 * t, False)
        self.assertAlmostEqual(p.wait(1.12, 5, 1.32, 0.16, floor="recent"), 0.04)
        self.assertIsNone(p.wait(1.25, 5, 1.32, 0.16))
        p.observe(4, 1.16, True)
        self.assertIsNone(p.wait(1.16, 4, 1.32, 0.16))
        self.assertEqual(p.valid, 0)
        self.assertEqual(len(p.receipts), 1)

    def test_fallback(self):
        for n in (0, 5):
            with self.assertRaises(ValueError):
                attach(SimpleNamespace(max_listen=n, receipt_gate=object()), 0.12, 0.16)
        r = SimpleNamespace(
            max_listen=0,
            receipt_gate=None,
            worker=SimpleNamespace(deliver=None),
            _send_wait=lambda i: None,
            sent_speech_epoch=4,
            published=0,
            earliest_play=2,
        )
        p = attach(r, 0.16, 0.16, breaker=True)
        p.completed(4, 0.16, 0.16)
        self.assertIsNone(p.blocked)
        p.completed(4, 0.161, 0.16)
        self.assertEqual(p.blocked, 4)
        item = SimpleNamespace(
            speech_samples=6,
            response_start=10,
            batch=SimpleNamespace(audio=SimpleNamespace(epoch=4, sample_start=5 * FS)),
        )
        p.wait = lambda *a, **kw: 0
        self.assertIsNone(r._send_wait(item))
        r.sent_speech_epoch = item.batch.audio.epoch = 5
        self.assertEqual(r._send_wait(item), 0)
        item.speech_samples = 0
        self.assertIsNone(r._send_wait(item))
