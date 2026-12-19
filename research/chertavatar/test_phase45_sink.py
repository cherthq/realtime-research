"""Independent clocks, held ticks and completeness for a five-minute call."""

import hashlib
from pathlib import Path
import socket
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from phase45 import pipe_clock as pc
from phase45.sink import check_wire, schedule
from phase45.pipe_report import study, qualify


class ClockTest(unittest.TestCase):
    def test_source_and_eof(self):
        self.assertEqual(schedule("mixc03"), ("call03", 384034, 300))
        self.assertEqual(schedule("longc04"), ("call04", 127135, 1800))
        for bad in ("longc05", "mixc02", "mixx03", ".../mixc09"):
            with self.assertRaises(ValueError):
                schedule(bad)
        a, b = socket.socketpair()
        with a, b:
            a.sendall(b"hello")
            a.shutdown(socket.SHUT_WR)
            self.assertEqual(pc.receive(b, 4), b"hell")
            with self.assertRaises(EOFError):
                pc.receive(b, 2)

    def test_display_counts(self):
        keep = [pc.visible(i, k) for i in range(25) for k in range(16)]
        self.assertEqual(
            np.flatnonzero(np.logical_not(keep)).tolist(), list(range(10, 400, 25))
        )
        self.assertEqual(sum(keep), 384)

    def test_gate(self):
        n = 470
        t = pd.DataFrame(
            dict(
                job="sink01",
                slot=range(n),
                exact=235,
                consumed=True,
                rng=False,
                wake=1,
                compute=450,
                send=4,
                active=63,
                reserved=79,
                receive=469,
                depth=1,
                reads=64,
                audio_max=0.3,
                audio_late=0,
                video_max=0.4,
                video_late=0,
                shown=[sum(pc.visible(i, j) for j in range(16)) for i in range(n)],
            )
        )

        def evaluate(x):
            return pd.DataFrame(study(x, pilot=True))

        self.assertTrue(qualify(evaluate(t)))
        for bad in (
            t.iloc[1:],
            t.assign(receive=449),
            t.assign(video_late=1),
            t.assign(exact=230),
            t.assign(shown=15),
        ):
            with self.assertRaises(ValueError):
                evaluate(bad)
        t.loc[0, "receive"] = 641
        self.assertFalse(qualify(evaluate(t)))
        t.loc[0, ["receive", "video_late", "video_max"]] = [510, 1, 42]
        self.assertFalse(qualify(evaluate(t)))

    @unittest.skipUnless(sys.platform == "linux", "Linux local media clock")
    def test_real_sink(self):
        expected = hashlib.sha256()
        screen = hashlib.sha256()
        pcm = np.arange(32 * 1920, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with pc.channel(folder, 2) as (a, _):
                for i in range(2):
                    for j in range(16):
                        x = bytes([16 * i + j]) * pc.FRAME
                        a.sendall(x)
                        expected.update(x)
                        if (89 + 16 * i + j) % 25 != 24:
                            screen.update(x)
                    a.sendall(pcm[i * 30720 : (i + 1) * 30720].tobytes())
            check_wire(folder, pcm, screen, [expected.hexdigest()])
            with self.assertRaises(ValueError):
                check_wire(folder, pcm[::-1], screen, [expected.hexdigest()])
