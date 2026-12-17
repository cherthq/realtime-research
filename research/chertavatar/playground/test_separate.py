"""Exercise the opt-in video-tail receiver against real H.264 and 24 kHz PCM."""

import asyncio
import sys
import time
import unittest
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt import FRAME, RATE, PromptCall
from realtime.contracts import HEIGHT, WIDTH, AudioChunk
from realtime.streaming import GeneratedBatch
from research.chertavatar.phase2.audio import downsample
from research.chertavatar.phase2.stream import FS, Edge, Paired, Pending

from phase3.cadence import play
from phase3.stitch import Offer
from phase4.separate import Release, pictures, score_wire, separate


@dataclass(frozen=True)
class Offered(GeneratedBatch):
    overlap: object


class Sink(PromptCall):
    def __init__(self):
        super().__init__("stream7", None, None, np.zeros(0, np.int16))
        self.trace, self.picture_hashes, self.picture_sizes = [], [], []
        self.first_reply = True
        self.origin = time.monotonic()
        self.started.set()

    async def deliver(self, item, packet, requested):
        start = len(self.video)
        await super().deliver(item, packet, requested)
        self.picture_sizes.append(len(self.video) - start)
        self.picture_hashes.append(None)
        b = self.blocks[-1]
        self.trace.append(
            [
                b["start"],
                len(b["motion"]),
                item.speech_samples,
                b["at"],
                0,
                0,
                b["epoch"],
            ]
        )


class TestTail(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.lane = Release()
        self.w = w = Sink()
        self.events = []
        self.r = SimpleNamespace(
            worker=w,
            published=37 * FS,
            optional_encoder=None,
            changed=asyncio.Event(),
            queue=deque(),
            _log=lambda key, **data: self.events.append((key, data)),
        )
        self.source = np.random.default_rng(98).integers(
            -15000, 15000, 32 * FS, dtype=np.int16
        )
        self.before, self.first, self.second = [
            Edge(i, tick * FS) for i, tick in enumerate((25, 57, 73))
        ]
        self.r.sent = self.first
        self.input = np.full((32, HEIGHT, WIDTH, 3), 90, np.uint8)
        self.alt = self.input.copy()
        self.alt[8:16] = 114
        self.alt[16:22] = 120

        def packet(tick):
            offset = (tick - 41) * FS
            x = self.source[offset : offset + 16 * FS]
            a = AudioChunk(
                "voice",
                w.buffer.epoch,
                tick * FS,
                x,
                16 * FS,
                self.source[offset + 16 * FS : offset + 23 * FS],
            )
            block = self.input[offset // FS : offset // FS + 16]
            if tick == 57:
                edge = self.second
                b = Offered(
                    a, block, 0.230, Offer(self.first, self.alt[8:16], self.alt[16:22])
                )
            else:
                edge = self.first
                b = GeneratedBatch(a, block, 0.183)
            return Pending(edge, Paired(b, offset, 16 * FS), 0.0, 0.0)

        v = self.input[:1].repeat(41, axis=0)
        self.previous = None
        for tick, n, edge in ((0, 25, self.before), (25, 16, Edge(4, 41 * FS))):
            x = AudioChunk(
                "idle", w.buffer.epoch, tick * FS, np.zeros(n * FS, np.int16), n * FS
            )
            item = Paired(GeneratedBatch(x, v[:n], 0.01), 0, 0)
            data, self.previous = play(item, self.previous, True, "stream7", span=4)
            await w.deliver(item, data, 0)
        self.a, self.b = map(packet, [41, 57])
        self.blob, self.history = play(
            self.a.item, self.previous, True, "stream7", span=4
        )
        w.origin = time.monotonic() - 37 * FRAME / RATE

    async def submit(self):
        return await self.lane.send(self.r, self.a, self.blob, self.history)

    async def test_partial_release_corrects_only_unsent_frames(self):
        sender = asyncio.create_task(self.submit())
        await asyncio.sleep(0)
        self.assertIs(self.lane.pending, self.first)
        self.assertEqual(
            (len(self.w.audio[-1]), len(self.w.blocks[-1]["motion"])), (16 * FRAME, 8)
        )
        self.r.queue.append(self.b)
        self.r.changed.set()
        prev = await sender
        self.assertIsNone(self.lane.pending)
        self.assertEqual(self.events[-1][1]["selected"], 1)
        self.assertGreater(self.events[-1][1]["available_ms"], 0)
        follow = self.r.queue[0].item
        np.testing.assert_array_equal(follow.batch.frames, self.alt[16:])
        data, _ = play(follow, prev, True, "stream7", span=4)
        await self.w.deliver(follow, data, 0.0)
        np.testing.assert_array_equal(
            np.concatenate(self.w.audio), downsample(self.source)
        )
        self.assertEqual(sum(self.w.picture_sizes), len(self.w.video))
        [edge] = score_wire(self.w)
        self.assertEqual(edge["tick"], 57)
        self.assertAlmostEqual(edge["split"], 12, delta=2)  # 49 is the skipped tick.
        self.assertLess(edge["step"], 10)
        self.assertTrue(np.all(self.input == 90))

    async def test_cancel_during_encode_sends_original_tail(self):
        from phase4.separate import update

        loop = asyncio.get_running_loop()
        self.r.queue.append(self.b)

        def cancel(*args):
            value = update(*args)
            loop.call_soon_threadsafe(
                self.w.buffer.replace, "next", np.zeros(80, np.int16)
            )
            return value

        with patch("phase4.separate.update", cancel):
            self.assertIs(await self.submit(), self.history)
        self.assertEqual(self.events[-1][1]["selected"], 0)
        self.assertEqual(self.events[-1][1]["cancelled"], 1)
        self.assertIs(self.r.queue[0], self.b)
        self.assertEqual(len(self.w.blocks[-1]["motion"]), 16)
        self.assertEqual(score_wire(self.w), [])

    async def test_requires_media_margin_and_same_parent(self):
        self.r.published += FS
        self.assertIs(await self.submit(), self.history)
        self.assertEqual(self.events, [])
        q = replace(
            self.b,
            item=replace(
                self.b.item,
                batch=replace(
                    self.b.item.batch,
                    overlap=replace(
                        self.b.item.batch.overlap, parent=replace(self.first)
                    ),
                ),
            ),
        )
        self.r.queue.append(q)
        self.assertIsNone(await self.lane.choose(self.r, self.a, time.monotonic() + 1))
        self.r.queue[0] = self.b
        self.assertIsNone(await self.lane.choose(self.r, self.a, time.monotonic() - 1))
        self.assertIsNone(self.lane.pending)

    async def test_reject_truncated_payload_and_encoder_fault(self):
        with self.assertRaises(ValueError):
            separate(self.blob[:-1])
        with self.assertRaises(ValueError):
            pictures(b"bad", 8)
        self.r.queue.append(self.b)
        with patch("phase4.separate.update", side_effect=OSError("offline")):
            self.assertIs(await self.submit(), self.history)
        self.assertEqual(self.events[0][0], "video_tail_error")
        self.assertEqual(self.events[-1][1]["selected"], 0)
        self.assertEqual(score_wire(self.w), [])

    async def test_prediction_requires_actual_encoder_consumption(self):
        from phase4.rewind import check

        v = self.input[:1].repeat(41, axis=0)
        data = [(0, v[:25]), (25, v[25:]), (41, self.input[:16])]
        self.history_before = self.previous
        self.assertIsNone(self.history_before[1].encoder)
        new, _ = play(self.a.item, self.history_before, True, "stream7", span=4)
        await self.w.deliver(self.a.item, new, 0.0)
        stats = check(data, {0: 1, 25: 1, 41: 2}, self.w.video)
        self.assertEqual(stats["lost"], [41])
        self.assertNotEqual(stats["reference"], stats["actual"])
        self.assertEqual(len(stats["plain_steps"]), 1)
        with self.assertRaises(ValueError):
            check(data, {0: 1, 25: 1, 41: 1}, self.w.video)
