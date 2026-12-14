"""CPU tests of the actual call scheduler. GPU states are opaque tokens here."""

import asyncio
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from call import Call
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import HEIGHT, WIDTH, AudioChunk, ResponseBuffer
from realtime.streaming import GeneratedBatch
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.audio import (
    MatchedPCM,
    downsample,
    inspect_sink,
    packet_pcm,
)
from research.chertavatar.phase2.stream import Edge, preview, ready
from research.chertavatar.phase2.timing import ArrivalTimes, stages


class Windows(unittest.TestCase):
    def test_pairing_does_not_hide_changed_provider_audio(self):
        shared = []

        def convert(source, value):
            converter = Mock()
            converter.push.return_value = np.array([value], dtype=np.int16)
            return MatchedPCM(converter, shared).push(source)

        self.assertEqual(convert(b"a", 32767).item(), 32767)
        self.assertEqual(convert(b"a", 32765).item(), 32767)
        with self.assertRaises(ValueError):
            convert(b"a", -32768)
        with self.assertRaises(ValueError):
            convert(b"b", 32767)

    def test_playback_pcm_is_a_single_filter_even_at_midword_boundaries(self):
        rng = np.random.default_rng(825)
        x = rng.integers(-20000, 20000, size=16 * FS * 4, dtype=np.int16)
        wave, blocks, packets = [], [], []
        tail = None
        n = 16 * FS
        for i in range(0, len(x), n):
            left, right = x[i : i + n], x[i + n : i + n + 7 * FS]
            a = AudioChunk("s", 1, i, left, n, right)
            raw, tail = packet_pcm(a, tail)
            wave.append(np.frombuffer(raw, "<i2"))
            blocks.append({"at": i // 2, "epoch": 1, "speechSamples": n})
            packets.append((1, left))
        report = inspect_sink(blocks, wave, packets)
        self.assertEqual(report["resample_peak"], 0)
        self.assertEqual(report["inserted_ms"], 0)
        self.assertEqual(report["overlap_ms"], 0)
        # A cancelled epoch must never leak filter state into new audio.
        silent, _ = packet_pcm(AudioChunk("q", 2, len(x), x[:n] * 0, n), tail)
        self.assertFalse(any(silent))
        # Sanity check that these inputs actually exercise the packet edges.
        self.assertFalse(np.array_equal(downsample(x[:n]), wave[0]))

    def test_audit_separates_inserted_quiet_from_lost_samples(self):
        x = np.zeros(FS, np.int16)
        blocks = [
            {"at": i * (FS // 2 + 480), "epoch": 7, "speechSamples": FS}
            for i in range(2)
        ]
        report = inspect_sink(blocks, [x[::2]] * 2, [(7, x)] * 2)
        self.assertEqual(report["inserted_ms"], 20)
        with self.assertRaises(ValueError):
            inspect_sink(blocks, [x[:2]] * 2, [(7, x)] * 2)

    def test_no_padding_mid_word_or_consumption_on_preview(self):
        b = ResponseBuffer()
        epoch = b.begin("a")
        wave = np.arange(23 * FS, dtype=np.int16)
        b.append("a", epoch, wave[:-1])
        edge = Edge(1, 25 * FS)
        self.assertFalse(ready(b, 23 * FS))
        with self.assertRaises(ValueError):
            preview(b, edge, 7, True)
        b.append("a", epoch, wave[-1:])
        a, start, n = preview(b, edge, 7, True)
        self.assertEqual((start, n, b.position), (0, 16 * FS, 0))
        np.testing.assert_array_equal(b.samples, wave)
        np.testing.assert_array_equal(np.concatenate((a.pcm, a.lookahead)), wave)

    def test_audio_ready_observed_at_arrival_and_cleared_on_cut(self):
        obs = ArrivalTimes()
        b = ResponseBuffer()
        epoch = b.begin("a")
        b.append("a", epoch, np.ones(16 * FS, dtype=np.int16))
        obs.observe(b, 1.5)
        self.assertEqual(obs.times[16], 1.5)
        self.assertNotIn(23, obs.times)
        b.finish("a", epoch)
        obs.observe(b, 1.8)
        a, _, _ = preview(b, Edge(1, 25 * FS), 7, True)
        obs.request(a, 2)
        self.assertEqual(obs.lookup(a, 2), 1.8)
        b.cancel()
        obs.observe(b, 3)
        self.assertEqual(obs.times, {})
        self.assertIsNone(obs.lookup(a, 3))

    def test_additive_breakdown_and_overlap(self):
        args = {
            "end": 1,
            "voice": 1.4,
            "available": 2,
            "requested": 2.1,
            "compute": 0.48,
            "encoded": 2.62,
            "delivered": 2.67,
            "start": 2.8,
            "audible": 2.88,
        }
        parts = stages(**args)
        self.assertAlmostEqual(sum(parts.values()), 1880)
        self.assertAlmostEqual(parts["queue"], 130)
        self.assertAlmostEqual(parts["leading"], 80)
        self.assertIsNone(stages(**{**args, "available": None}))
        self.assertIsNone(stages(**{**args, "voice": 0.9}))


class Streaming(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.out = asyncio.Queue()
        socket = AsyncMock()
        socket.send_bytes = self.out.put
        self.w = Call(
            socket, "stream7", True, self.render, lambda item, *_: (item, None)
        )
        self.started = asyncio.Queue()
        self.gate = None
        self.preemptible = False
        self.saved = set()
        self.tasks = []

    async def render(self, a, mode, first, onset, last, request):
        if not first:
            self.assertIn(request.parent, self.saved)
            self.assertTrue(set(request.retain) <= self.saved)
        self.saved = set(request.retain) | set(request.children)
        await self.started.put((a, request))
        if a.response_id != "idle" and self.gate:
            await self.gate.wait()
            if self.preemptible and request.stop.is_set():
                raise RenderAborted
        out = []
        for child in request.children:
            f = a.valid_samples // FS
            out.append(
                GeneratedBatch(
                    replace(a, sample_start=child.position - a.valid_samples),
                    np.broadcast_to(np.uint8(0), (f, HEIGHT, WIDTH, 3)),
                    0.5,
                )
            )
        return tuple(out)

    async def asyncTearDown(self):
        self.w.closed = True
        for t in self.tasks:
            t.cancel()
        for result in await asyncio.gather(*self.tasks, return_exceptions=True):
            if isinstance(result, Exception):
                raise result

    async def start(self):
        self.tasks = [
            asyncio.create_task(task())
            for task in (self.w.runner.generate, self.w.publish)
        ]
        item = await self.take()
        self.assertEqual(len(item.batch.frames), 25)
        await self.next_request()
        idle, req = await self.next_request()
        self.assertEqual(idle.response_id, "idle")
        self.assertEqual(len(req.children), 2)

    async def take(self):
        return await asyncio.wait_for(self.out.get(), 2)

    async def next_request(self):
        return await asyncio.wait_for(self.started.get(), 2)

    async def test_midpoint_replaces_only_unpublished_idle(self):
        await self.start()
        w = self.w
        # 480 ms of initial media remain. Target the next midpoint.
        w.progress(13)
        wave = np.arange(16 * FS + 421, dtype=np.int16)
        w.buffer.replace("reply", wave)
        audio, req = await self.next_request()
        self.assertEqual((req.parent.position, audio.response_id), (41 * FS, "reply"))
        w.progress(25)
        idle = await self.take()
        self.assertEqual(idle.speech_samples, 0)
        w.progress(41)
        a = await self.take()
        w.progress(57)
        b = await self.take()
        self.assertEqual((a.response_start, b.response_start), (0, 16 * FS))
        self.assertEqual(b.speech_samples, 421)
        actual = np.concatenate([x.batch.audio.pcm[: x.speech_samples] for x in (a, b)])
        np.testing.assert_array_equal(actual, wave)
        self.assertEqual(w.runner.stats["replaced"], 1)
        self.assertEqual(w.sent, 73)
        w.progress(73)
        self.assertFalse(w.response_active)

    async def test_missed_deadline_retries_from_surviving_branch(self):
        await self.start()
        w = self.w
        self.gate = asyncio.Event()
        wave = np.arange(1500, dtype=np.int16)
        w.buffer.replace("s", wave)
        a, request = await self.next_request()
        self.assertEqual(request.parent.position, 25 * FS)
        w.progress(25)
        old = await self.take()
        self.assertFalse(old.speech_samples)
        self.assertEqual(w.buffer.position, 0)
        self.gate.set()
        retry, new = await self.next_request()
        self.assertGreater(new.parent.position, request.parent.position)
        np.testing.assert_array_equal(retry.pcm, a.pcm)
        while w.sent * FS < new.parent.position:
            w.progress(w.sent)
            self.assertFalse((await self.take()).speech_samples)
        w.progress(w.sent)
        item = await self.take()
        self.assertEqual(item.speech_samples, 1500)
        self.assertEqual(w.buffer.position, 1500)
        self.assertEqual(w.runner.stats["late_branch"], 1)

    async def test_cancel_while_rendering_does_not_publish_stale_pcm(self):
        await self.start()
        w = self.w
        self.gate = asyncio.Event()
        w.buffer.replace("old", np.ones(1700, dtype=np.int16))
        a, _ = await self.next_request()
        await w.cancel_media()
        self.gate.set()
        w.buffer.replace("new", np.full(257, 7, dtype=np.int16))
        fresh, _ = await self.next_request()
        self.assertGreater(fresh.epoch, a.epoch)
        w.progress(25)
        item = await self.take()
        self.assertEqual(item.batch.audio.response_id, "new")
        self.assertEqual(w.runner.stats["stale_render"], 1)
        self.assertTrue(np.all(item.batch.audio.pcm[:257] == 7))

    async def test_cancel_after_render_removes_uncommitted_descendants(self):
        await self.start()
        w = self.w
        w.progress(5)
        w.buffer.replace("old", np.ones(20 * FS, dtype=np.int16))
        await self.next_request()
        await self.next_request()
        self.assertTrue(w.runner.pending_speech)
        await w.cancel_media()
        self.assertFalse(w.runner.pending_speech)
        self.assertFalse(w.response_active)
        w.progress(25)
        self.assertEqual((await self.take()).speech_samples, 0)
        self.assertEqual(w.runner.stats["cancelled"], 1)

    async def test_abort_reuses_surviving_cursor_and_keeps_new_words(self):
        await self.start()
        w = self.w
        self.gate = asyncio.Event()
        self.preemptible = True
        w.buffer.replace("old", np.ones(16 * FS, np.int16))
        _, old = await self.next_request()
        self.assertFalse(old.stop.is_set())
        w.buffer.replace("fresh", np.full(39, 348, np.int16))
        self.assertTrue(old.stop.is_set())
        self.gate.set()
        _, fresh = await self.next_request()
        self.assertIs(old.parent, fresh.parent)
        self.assertFalse(fresh.stop.is_set())
        w.progress(25)
        item = await self.take()
        self.assertEqual(item.speech_samples, 39)
        self.assertTrue(np.all(item.batch.audio.pcm[:39] == 348))
        self.assertEqual(w.runner.stats["aborted"], 1)
        self.assertFalse(w.runner.pending_speech)

    async def test_unfinished_utterance_never_gets_an_idle_insert(self):
        await self.start()
        w = self.w
        epoch = w.buffer.begin("q")
        w.buffer.append("q", epoch, np.ones(23 * FS, dtype=np.int16))
        await self.next_request()
        w.progress(25)
        self.assertEqual((await self.take()).speech_samples, 16 * FS)
        w.progress(41)
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(self.started.get(), 0.04)
        w.buffer.finish("q", epoch)
        self.assertEqual((await self.take()).speech_samples, 7 * FS)
