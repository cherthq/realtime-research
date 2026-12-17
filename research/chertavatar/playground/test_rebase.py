"""Protect the moved idle boundary and the unmodified speech clock."""

import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1]))
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import AudioChunk
from realtime.scripts.resume_replay import VirtualLoop
from realtime.streaming import HEIGHT, WIDTH, GeneratedBatch
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import (
    ACTIVE_RESERVE,
    REPLACE_RESERVE,
    Edge,
    Paired,
    Pending,
)

from phase4.onset import install
from phase4.rebase import divide


class IdleClock(unittest.TestCase):
    def setUp(self):
        self.audio = AudioChunk(
            "idle",
            0,
            57 * FS,
            np.zeros(16 * FS, np.int16),
            16 * FS,
            np.zeros(7 * FS, np.int16),
        )
        x = np.broadcast_to(
            np.arange(16, dtype=np.uint8)[:, None, None, None], (16, HEIGHT, WIDTH, 3)
        )
        self.item = Paired(GeneratedBatch(self.audio, x, 0.4), 0, 0)
        self.packet = Pending(Edge(32, 73 * FS), self.item, 1.0, 1.4)

    def test_keeps_complete_fallback_and_new_origin(self):
        a, b = divide(self.packet, 42)
        self.assertEqual(
            (a.end.token, a.end.position, a.end.origin), (42, 65 * FS, 65 * FS)
        )
        self.assertTrue(a.end.front)
        self.assertIs(a.end.fallback, b.end)
        self.assertIs(b.end, self.packet.end)
        self.assertEqual(b.item.batch.audio.sample_start, 65 * FS)
        for part in (a, b):
            self.assertEqual(part.item.batch.audio.valid_samples, 8 * FS)
            self.assertFalse(part.item.batch.audio.pcm.any())
            self.assertEqual(len(part.item.batch.frames), 8)
            self.assertEqual(part.item.speech_samples, 0)
        full = np.concatenate([p.item.batch.frames for p in (a, b)])
        np.testing.assert_array_equal(full, self.item.batch.frames)
        with self.assertRaises(ValueError):
            divide(a, 100)

    def test_rejects_any_non_silent_state(self):
        for field in ("pcm", "lookahead"):
            signal = getattr(self.audio, field)
            signal[-1] = 1
            with self.assertRaises(ValueError):
                divide(self.packet, 42)
            signal[-1] = 0
        for item in (
            replace(self.item, speech_offset=1),
            replace(self.item, speech_samples=1),
            replace(
                self.item,
                batch=replace(
                    self.item.batch, audio=replace(self.audio, response_id="s")
                ),
            ),
        ):
            with self.assertRaises(ValueError):
                divide(replace(self.packet, item=item), 42)
        with self.assertRaises(ValueError):
            divide(replace(self.packet, end=Edge(32, 74 * FS)), 42)

    def test_gpu_and_wire_stalls_keep_the_original_audio(self):
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        choices = []
        with patch.object(time, "monotonic", loop.time):
            for challenge in ("normal", "combined120"):
                for phase in range(1, 32, 4):

                    def play(mode, phase=phase, challenge=challenge):
                        policy = []
                        result = loop.run_until_complete(
                            simulate(
                                phase,
                                "stream7",
                                160,
                                (0.330, 0.205),
                                ACTIVE_RESERVE,
                                REPLACE_RESERVE,
                                0.07,
                                challenge,
                                tune=lambda r: policy.append(install(mode, r)),
                            )
                        )
                        if mode == "shiftD":
                            self.assertLessEqual(len(policy[0].chosen), 1)
                            choices.extend(policy[0].chosen)
                        return result

                    base, next_run = play("joint7"), play("shiftD")
                    self.assertIn(base["wait_ms"] - next_run["wait_ms"], (0, 320))
                    for metric in ("late", "stalls_ms", "exposed_ms"):
                        self.assertLessEqual(next_run[metric], base[metric] + 0.05)
        self.assertTrue(choices)
        for tick, pad, slack in choices:
            self.assertEqual((tick - 25) % 16, 8)
            self.assertEqual(pad, 0)
            self.assertGreaterEqual(slack, 0.7)


class QuietVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(632)
        cls.x = np.tile(
            rng.integers(0, 255, (1, 384, 512, 3), dtype=np.uint8), (96, 1, 1, 1)
        )
        cls.x[:, :70, :50] = np.arange(96, dtype=np.uint8)[:, None, None, None]

    def emit(self, widths, frames=None, history=None, tick=25):
        from phase4.continuity import packet

        pos = 0
        sent = []
        if frames is None:
            frames = self.x
        for n in widths:
            part, history = packet(frames[pos : pos + n], tick + pos, history)
            sent.append(part)
            pos += n
        return b"".join(sent), history

    def test_split_at_any_eighth_frame(self):
        from phase2.codec_probe import decoded

        expected, _ = self.emit([16] * 6)
        for at in range(4):
            # The new response can straddle picture 64.
            altered, _ = self.emit([16] * at + [8] + [16] * (5 - at) + [8])
            self.assertEqual(altered, expected)
        self.assertEqual(len(list(decoded(expected))), 96)

    def test_rejected_suffix_and_bad_bytes(self):
        from phase2.codec_probe import decoded
        from phase4.continuity import packet

        expected, _ = self.emit([16] * 4)
        front, h = self.emit([16, 16, 8])
        # Advance the provisional encoder with a wholly different answer.
        packet(255 - self.x[40:56], 65, h)
        again, _ = self.emit([16, 8], self.x[40:64], h, 65)
        self.assertEqual(front + again, expected)
        with self.assertRaises(ValueError):
            packet(self.x[:8], 66, h)
        broken = replace(h, committed=((self.x[:16], b"bad"),))
        safe, _ = packet(self.x[40:56], 65, broken)
        self.assertEqual(len(list(decoded(safe))), 16)

    def test_bad_span(self):
        from phase4.continuity import packet

        with self.assertRaises(ValueError):
            packet(self.x[:7], 0, None)

    def test_exact_controlled_movie(self):
        from video_codec import encode

        from phase3.cadence import packet as normal
        from phase4.codec_fork import encode_all, evaluate
        from phase4.continuity import packet

        def original(x, tick, prior):
            if len(x) == 8:
                return encode(x, True), None
            return normal(x, tick, prior, span=4)

        items = [
            (t, self.x[t : t + n])
            for t, n in [(0, 25), (25, 16), (41, 8), (49, 16), (65, 16)]
        ]
        attempts = {t: 1 + int(t == 41) for t, _ in items}
        for method in [packet, original]:
            raw = b"".join(encode_all(items, attempts, method))
            row = evaluate(items, 49, attempts, original, raw, method is packet)
            self.assertTrue(row["split"] and row["independent"])
            self.assertFalse(row["continued"])
            with self.assertRaises(ValueError):
                evaluate(items, 49, attempts, original, raw[:-2], method is packet)
