"""CPU tests of the actual call scheduler. GPU states are opaque tokens here."""

import asyncio
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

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
from research.chertavatar.phase2.codec_probe import decoded, study
from research.chertavatar.phase2.recovery import tone, validate
from research.chertavatar.phase2.simulate import VirtualLoop, simulate
from research.chertavatar.phase2.stream import MAX_PENDING, Edge, preview, ready
from research.chertavatar.phase2.timing import ArrivalTimes, CutClock, stages
from video_codec import encode, encode_pair


class Windows(unittest.TestCase):
    def test_paired_prefix_survives_an_abandoned_encoded_suffix(self):
        rng = np.random.default_rng(122)
        head = rng.integers(0, 255, (16, HEIGHT, WIDTH, 3), dtype=np.uint8)
        discarded = np.zeros_like(head)
        alternate = head[::-1].copy()
        initial, state = encode_pair(head, 25, None)
        self.assertEqual(initial, encode(head, True))
        with self.assertRaises(ValueError):
            encode_pair(discarded, 57, state)
        old, _ = encode_pair(discarded, 41, state)
        self.assertEqual(initial + old, encode(np.vstack([head, discarded]), True))
        fresh, end = encode_pair(alternate, 41, state)
        self.assertIsNone(end)
        self.assertEqual(initial + fresh, encode(np.vstack([head, alternate]), True))
        self.assertEqual(sum(1 for _ in decoded(initial + fresh)), 32)
        state.sent = b"different prefix"
        safe, _ = encode_pair(discarded, 41, state)
        self.assertEqual(safe, encode(discarded, True))
        self.assertEqual(sum(1 for _ in decoded(safe)), 16)

    def test_native_geometry_survives_the_research_packet_encoder(self):
        from research.chertavatar.phase3.cadence import packet

        frames = np.full((16, 480, 640, 3), 147, np.uint8)
        startup = encode(np.repeat(frames[:1], 25, axis=0), True)
        first, state = packet(frames, 25, None, span=2)
        with self.assertRaises(ValueError):
            packet(frames[:, :384, :512], 41, state, span=2)
        second, end = packet(frames, 41, state, span=2)
        self.assertIsNone(end)
        self.assertEqual(
            [frame.shape[:2] for frame in decoded(startup + first + second)],
            [(480, 640)] * 57,
        )

    def test_rollback_consumes_encoder_but_never_reuses_discarded_pictures(self):
        from research.chertavatar.phase3.cadence import packet

        frames = np.full((64, HEIGHT, WIDTH, 3), 147, np.uint8)
        frames[16:32, 150:170] = 100
        frames[32:48, 200:220] = 175
        frames[48:, 260:280] = 195
        first, state = packet(frames[:16], 25, None, span=4)
        self.assertEqual(first, encode(frames[:16], True))
        with self.assertRaises(ValueError):
            packet(frames[16:32], 57, state, span=4)
        with self.assertRaises(ValueError):
            packet(frames[16:32], 41, state, span=2)
        second, saved = packet(frames[16:32], 41, state, span=4)
        third, after = packet(frames[32:48], 57, saved, span=4)
        fourth, end = packet(frames[48:], 73, after, span=4)
        self.assertIsNone(end)
        self.assertEqual(first + second + third + fourth, encode(frames, True))
        # The third and fourth packets were never committed. Select a new
        # continuation from the second, whose encoder was already consumed.
        retry, reset = packet(frames[48:], 57, saved, span=4)
        self.assertEqual(retry, encode(frames[48:], True))
        self.assertEqual(reset.used, 1)
        received = list(decoded(first + second + retry))
        self.assertEqual(len(received), 48)
        self.assertTrue(np.array_equal(received[32:], list(decoded(retry))))

    def test_codec_controls_align_on_original_time_after_a_crop(self):
        frames = np.full((49, HEIGHT, WIDTH, 3), 95, np.uint8)
        frames[21:, 120:180, 240:280] = 115
        edges = list(study(frames, 11))
        self.assertEqual([e["tick"] for e in edges], [32, 48])
        for mode in ("raw", "short", "native", "single"):
            self.assertGreater(edges[0][mode], 0)
            self.assertEqual(edges[1][mode], 0)
        with self.assertRaises(ValueError):
            list(decoded(b"\x00\x00\x00\x03X"))

    def test_delayed_receipts_cannot_strand_the_speech_continuation(self):
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        with patch.object(time, "monotonic", loop.time):

            def run(lead, guard):
                return loop.run_until_complete(
                    simulate(
                        0,
                        "standby7",
                        100,
                        (0.57, 0.46),
                        0.3,
                        0.14,
                        0.04,
                        "receipt",
                        lead,
                        guard,
                    )
                )

            regular, short, guarded = run(4, False), run(2, False), run(2, True)

            def spike(lead, guard):
                return loop.run_until_complete(
                    simulate(
                        0,
                        "standby7",
                        100,
                        (0.57, 0.46),
                        0.3,
                        0.14,
                        0.04,
                        "wire120",
                        lead,
                        guard,
                    )
                )

            early, safer, base = spike(2, True), spike(3, True), spike(4, False)
        self.assertGreater(short["stalls_ms"], 0)
        self.assertEqual(guarded["stalls_ms"], 0)
        self.assertEqual(guarded["wait_ms"], regular["wait_ms"])
        self.assertGreater(early["stalls_ms"], safer["stalls_ms"])
        self.assertEqual(safer["stalls_ms"], base["stalls_ms"])

    def test_earlier_continuations_trade_cancellability_for_playback_reserve(self):
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        with patch.object(time, "monotonic", loop.time):

            def trial(lead):
                return loop.run_until_complete(
                    simulate(
                        0,
                        "stream7",
                        100,
                        (0.57, 0.46),
                        0.3,
                        0.14,
                        0.04,
                        "combined120",
                        lead,
                    )
                )

            original, early = trial(4), trial(7)
        self.assertEqual(original["wait_ms"], early["wait_ms"])
        self.assertGreater(original["stalls_ms"], 0)
        self.assertEqual(early["stalls_ms"], 0)
        self.assertGreater(early["exposed_ms"], original["exposed_ms"])

    def test_extra_reserve_never_commits_the_first_word_or_an_idle_packet(self):
        r = Call(None, "stream7", True, None, None).runner
        self.assertEqual(r.continuation_lead, 4)
        r.continuation_lead = 7
        r.sent_speech_epoch = 3
        item = Mock(speech_samples=16 * FS, response_start=0)
        item.batch.audio.epoch = 3
        item.batch.audio.sample_start = 41 * FS
        r.published = 34 * FS
        self.assertIsNone(r._send_wait(item))
        item.response_start = 16 * FS
        self.assertEqual(r._send_wait(item), 0)
        item.batch.audio.epoch = 4
        self.assertIsNone(r._send_wait(item))
        item.batch.audio.epoch = 3
        item.speech_samples = 0
        self.assertIsNone(r._send_wait(item))

    def test_timer_at_continuation_still_needs_real_receipts(self):
        w = Call(None, "stream7", True, None, None)
        r = w.runner
        r.deadline_guard = True
        r.continuation_lead = 3
        r.sent_speech_epoch = 5
        item = Mock(speech_samples=16 * FS, response_start=16 * FS)
        item.batch.audio.epoch = 5
        item.batch.audio.sample_start = 41 * FS
        r.published = 36 * FS
        r.earliest_play = 9.16
        with patch.object(time, "monotonic", return_value=9.0):
            self.assertIsNone(r._send_wait(item))
            r.published += FS
            self.assertAlmostEqual(r._send_wait(item), 0.04)
            item.response_start = 0
            self.assertEqual(r._send_wait(item), 0)
            item.response_start = 16 * FS
            item.batch.audio.epoch = 6
            self.assertEqual(r._send_wait(item), 0)

    def test_cut_wakes_when_playout_is_announced_between_provider_packets(self):
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        clock = CutClock()

        async def wait():
            self.assertFalse(await clock.cut_before(0.25, 80))
            loop.call_later(0.15, clock.audible_at, 0.52)
            # Next provider packet at 1 s. The independent deadline is 600 ms.
            self.assertTrue(await clock.cut_before(1, 80))
            self.assertAlmostEqual(loop.time(), 0.6)
            self.assertFalse(await clock.cut_before(1, None))
            self.assertAlmostEqual(loop.time(), 1)

        with patch.object(time, "monotonic", loop.time):
            loop.run_until_complete(wait())

    def test_public_simulation_recovers_a_missed_replacement_without_cutting_audio(
        self,
    ):
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        with patch.object(time, "monotonic", loop.time):
            for problem in ("normal", "gpu", "receipt", "provider"):
                result = loop.run_until_complete(
                    simulate(
                        16, "stream7", 100, (0.61, 0.50), 0.30, 0.14, 0.04, problem
                    )
                )
                self.assertEqual(result["stalls_ms"], 0)
                self.assertEqual(result["late"], int(problem == "gpu"))

    def test_recovery_validator_checks_samples_before_and_after_the_mute(self):
        signal = tone(3, 640)
        wave = downsample(signal)
        t = 5200
        wave[t:] = 0
        call = Mock(
            handed=[(7, signal)],
            blocks=[{"epoch": 7, "speechSamples": len(signal), "at": 1000}],
            audio=[wave],
        )
        self.assertEqual(validate(call, 7, signal, t + 1000), (t, 0))
        wave[-1] = 1
        with self.assertRaisesRegex(ValueError, "survived"):
            validate(call, 7, signal, t + 1000)
        wave[0] += 1
        with self.assertRaisesRegex(ValueError, "continuous"):
            validate(call, 7, signal, t + 1000)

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
        self.assertLessEqual(len(request.retain), MAX_PENDING + 1)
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

    async def test_optional_join_decodes_both_sides_with_unbroken_audio(self):
        import json
        from dataclasses import dataclass
        from functools import partial

        from research.chertavatar.phase2.stream import Paired, Pending
        from research.chertavatar.phase3.cadence import play
        from research.chertavatar.phase3.stitch import Offer, Opportunistic

        @dataclass(frozen=True)
        class Offered(GeneratedBatch):
            overlap: object

        entered = asyncio.Event()

        class Lane(Opportunistic):
            def offer(self, *args):
                super().offer(*args)
                if self.pending is not None:
                    entered.set()

        worker = self.w
        runner = worker.runner
        worker.encode = partial(play, span=4)
        runner.optional_encoder = lane = Lane()
        n = 16 * FS
        worker.sent = 25
        runner.sent = Edge(0, 25 * FS)
        worker.progress(25)
        epoch = worker.buffer.epoch
        starts = (25, 41, 57)
        source = np.random.default_rng(1707).integers(
            -14000, 14000, size=3 * n, dtype=np.int16
        )
        planned = np.full((48, HEIGHT, WIDTH, 3), 80, dtype=np.uint8)
        offered = planned.copy()
        offered[24:32] = 140
        offered[32:38] = 200
        for i, tick in enumerate(starts):
            look = np.zeros(7 * FS, np.int16)
            if i < 2:
                look[:] = source[(i + 1) * n : (i + 1) * n + len(look)]
            a = AudioChunk(
                "voice", epoch, tick * FS, source[i * n : (i + 1) * n], n, look
            )
            rgb = planned[16 * i : 16 * (i + 1)]
            if i == 2:
                proposal = Offer(runner.queue[-1].end, offered[24:32], offered[32:38])
                batch = Offered(a, rgb, 0.35, proposal)
            else:
                batch = GeneratedBatch(a, rgb, 0.25)
            runner.pending_speech[epoch] += 1
            edge = Edge(i + 1, (tick + 16) * FS)
            runner.queue.append(
                Pending(
                    edge, Paired(batch, i * n, n), time.monotonic(), time.monotonic()
                )
            )
        self.tasks = [asyncio.create_task(worker.publish())]
        media = [await self.take()]
        await asyncio.wait_for(entered.wait(), 2)
        await asyncio.wait_for(lane.pending[2], 2)
        for tick in starts[1:]:
            worker.progress(tick)
            media.append(await self.take())
        self.assertEqual(runner.stats["join_selected"], 1)
        pictures, pcm = [], []
        for start, blob in zip(starts, media, strict=True):
            k = 4 + int.from_bytes(blob[:4], "big")
            h = json.loads(blob[4:k])
            self.assertEqual(h["start"], start)
            pcm.append(blob[k : k + h["audioSize"]])
            pictures.append(blob[k + h["audioSize"] :])
        np.testing.assert_array_equal(
            np.frombuffer(b"".join(pcm), np.int16), downsample(source)
        )
        decoded_frames = np.stack(list(decoded(b"".join(pictures))))
        self.assertEqual(len(decoded_frames), 48)
        self.assertLess(abs(decoded_frames.astype(float) - offered).max(), 5)
        self.assertTrue(np.all(planned == 80))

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

    async def test_inset_retains_lookahead_and_counts_only_real_speech(self):
        await self.start()
        w = self.w
        w.runner.max_listen = 8
        w.progress(2)  # 23 ticks of the initial packet remain.
        e = w.buffer.begin("voice")
        wave = np.arange(16 * FS, dtype=np.int16)
        w.buffer.append("voice", e, wave)
        audio, req = await self.next_request()
        self.assertEqual(req.parent.position, 25 * FS)
        self.assertFalse(np.any(audio.pcm[: 7 * FS]))
        np.testing.assert_array_equal(audio.pcm[7 * FS :], wave[: 9 * FS])
        np.testing.assert_array_equal(audio.lookahead, wave[9 * FS :])
        w.progress(25)
        item = await self.take()
        self.assertEqual(item.speech_offset, 7 * FS)
        self.assertFalse(item.speech_at(6, e))
        self.assertTrue(item.speech_at(7, e))
        self.assertFalse(item.speech_at(16, e))
        self.assertEqual(w.buffer.position, 9 * FS)
        w.progress(32)
        self.assertEqual(w.played, 0)
        w.progress(34)
        self.assertEqual(w.played, 2 * FS)
        # A resumed response cannot get a new silent prefix, even near a deadline.
        with self.assertRaises(ValueError):
            preview(w.buffer, req.children[0], 7, True, 7)
        w.buffer.finish("voice", e)
        w.progress(41)
        final = await self.take()
        self.assertEqual(
            (final.speech_offset, final.response_start, final.speech_samples),
            (0, 9 * FS, 7 * FS),
        )
        w.progress(57)
        self.assertEqual(w.played, len(wave))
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

    async def standby_branch(self):
        await self.start()
        w = self.w
        w.runner.prepare_idle = True
        w.progress(5)  # Leave time for two speech packets to be ready together.
        samples = np.arange(32 * FS, dtype=np.int16)
        w.buffer.replace("message", samples)
        await self.next_request()
        await self.next_request()
        w.progress(21)
        front = await self.take()
        np.testing.assert_array_equal(front.batch.audio.pcm, samples[: 16 * FS])
        standby, req = await self.next_request()
        self.assertEqual(standby.response_id, "idle")
        self.assertEqual(req.parent, w.runner.sent)
        self.assertEqual(w.runner.queue[0].item.speech_samples, 16 * FS)
        self.assertEqual(w.runner.stats["standby_started"], 1)
        return samples

    async def test_standby_cannot_win_without_confirmed_cancellation(self):
        samples = await self.standby_branch()
        w = self.w
        w.progress(37)
        back = await self.take()
        self.assertEqual(back.response_start, 16 * FS)
        np.testing.assert_array_equal(back.batch.audio.pcm, samples[16 * FS :])
        w.progress(57)
        await self.next_request()
        self.assertEqual(w.runner.stats["standby_discarded"], 1)
        self.assertFalse(w.runner.stats["standby_used"])
        self.assertFalse(w.response_active)

    async def test_standby_keeps_the_last_sent_parent_after_cancel(self):
        await self.standby_branch()
        w = self.w
        await w.cancel_media()
        w.progress(37)
        back = await self.take()
        self.assertEqual(
            (back.speech_samples, back.batch.audio.sample_start), (0, 41 * FS)
        )
        self.assertFalse(np.any(back.batch.audio.pcm))
        self.assertEqual(w.runner.stats["standby_used"], 1)
        self.assertFalse(w.runner.pending_speech)

    async def test_timer_still_needs_a_receipt_and_observes_real_cancellation(self):
        r = self.w.runner
        r.deadline_guard = True
        r.continuation_lead = 2
        await self.standby_branch()
        self.assertIsNone(r._send_wait(r.queue[0].item))
        # A slow connection must never force the next packet out on time alone.
        r.earliest_play = time.monotonic() - 1
        self.assertIsNone(r._send_wait(r.queue[0].item))
        r.earliest_play = time.monotonic() + 0.16
        self.w.progress(37)
        await asyncio.sleep(0.005)
        self.assertTrue(self.out.empty())
        await self.w.cancel_media()
        packet = await self.take()
        self.assertEqual(packet.speech_samples, 0)
        self.assertEqual(r.stats["standby_used"], 1)

    async def test_many_turns_reuse_only_committed_ancestors(self):
        await self.start()
        w = self.w
        previous_sent = w.sent
        # No caller-side recovery pause. Alternate reply lengths and cover
        # every possible receipt position in the first packet before a cut.
        for i in range(64):
            w.runner.prepare_idle = i >= 32
            e = await w.begin_voice_response(f"r{i}")
            samples = np.full((16 + i % 17) * FS + 23, i + 1, dtype=np.int16)
            w.buffer.append(f"r{i}", e, samples)
            w.buffer.finish(f"r{i}", e)
            # Never trust an old receipt to advance or roll back the frontier.
            w.progress(0)
            for _ in range(MAX_PENDING + 2):
                w.progress(w.sent)
                item = await self.take()
                self.assertEqual(item.batch.audio.sample_start, previous_sent * FS)
                previous_sent += len(item.batch.frames)
                self.assertEqual(w.sent, previous_sent)
                if item.speech_samples:
                    break
            self.assertEqual(item.batch.audio.epoch, e)
            self.assertEqual(item.speech_samples, 16 * FS)
            self.assertEqual(item.response_start, 0)
            np.testing.assert_array_equal(item.batch.audio.pcm, samples[: 16 * FS])
            w.progress(w.sent - 16 + i % 16)
            self.assertEqual(w.played, (i % 16) * FS)
            self.assertLessEqual(len(w.runner.queue), MAX_PENDING)
            self.assertLessEqual(len(self.saved), MAX_PENDING + 3)
            self.assertLessEqual(len(w.unplayed), 1)
            self.assertFalse(w.buffer.append("late", e - 1, samples))
        await w.cancel_media()
        self.assertFalse(w.runner.pending_speech)
        self.assertFalse(w.unplayed)
        self.assertLessEqual(len(w.arrivals.attempts), 32)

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
