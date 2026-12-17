"""Check the offline admission policy against the actual interruption queue."""

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1]))
from call import Call
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import (
    ACTIVE_RESERVE,
    REPLACE_RESERVE,
    Edge,
    preview,
)

from phase4.onset import Costs, install, wait_for_full


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.now = 5.0
        self.clock = patch.object(time, "monotonic", lambda: self.now)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.call = c = Call(None, "stream7", True, None, None)
        self.runner = r = c.runner
        self.admission = install("paced7", r)
        r.compute_ema = 0.51
        c.sent = 73
        r.sent = Edge(23, c.sent * FS)
        self.source = s = np.arange(1, 18 * FS + 1, dtype=np.int16)
        self.epoch = c.buffer.begin("reply")
        self.assertTrue(c.buffer.append("reply", self.epoch, s))
        for tick in range(41, 59):
            self.now = 5.7 - (58 - tick) * 0.04
            c.progress(tick)
        self.assertTrue(r.receipt_gate.stable(self.now))

    def test_usable_slot_reads_exact_context_without_consuming_speech(self):
        r = self.runner
        e, yes, prefix = r._plan()
        self.assertEqual((e, yes, prefix), (r.sent, True, 5))
        a, pos, size = preview(self.call.buffer, e, r.look, yes, prefix)
        self.assertEqual((pos, size), (0, 11 * FS))
        self.assertEqual(a.sample_start, r.sent.position)
        self.assertFalse(a.pcm[: 5 * FS].any())
        np.testing.assert_array_equal(a.pcm[5 * FS :], self.source[:size])
        np.testing.assert_array_equal(a.lookahead, self.source[size:])
        self.assertEqual(self.call.buffer.position, 0)
        self.call.buffer.cancel()
        self.assertFalse(self.call.buffer.append("reply", self.epoch, self.source))
        self.assertEqual(self.admission.original(), r._plan())
        self.assertEqual(self.call.arrivals.times, {})

    def test_receipt_stall_disallows_partial_audio(self):
        self.now += 0.081
        self.assertFalse(self.admission.progress.stable(self.now))
        self.assertEqual(self.admission.original(), self.runner._plan())
        self.assertFalse(self.admission.chosen)

    def test_underrun_resets_receipt_window(self):
        self.call.progress(58, underrun=True)
        self.assertEqual(self.admission.progress.length, 0)
        self.assertEqual(self.admission.original(), self.runner._plan())
        self.assertFalse(self.admission.chosen)

    def test_ignored_when_next_deadline_or_epoch_is_uncertain(self):
        r = self.runner
        r.compute_ema += 0.120
        self.assertEqual(self.admission.original(), r._plan())
        r.compute_ema -= 0.120
        self.call.arrivals.epoch -= 1
        self.assertEqual(self.admission.original(), r._plan())
        self.assertEqual(self.admission.chosen, [])

    def test_no_reinstallation_or_unknown_profiles(self):
        with self.assertRaises(ValueError):
            install("pacedb7", self.runner)
        with self.assertRaises(ValueError):
            install("unknown", self.runner)
        with self.assertRaises(ValueError):
            Costs(maximum=9)
        with self.assertRaises(ValueError):
            Costs().bounds(58, 20 * FS, 3, 0.5, True)

    def test_veto_compares_with_the_whole_packet_at_this_deadline(self):
        # Two missing ticks and 270 ms for service total 350 ms. Guard
        # the ordinary path within 40 ms, including the equality case.
        self.assertTrue(wait_for_full(0.311, 0.270, 0.10, 2, 0.04))
        self.assertFalse(wait_for_full(0.309, 0.270, 0.10, 2, 0.04))
        self.assertTrue(wait_for_full(0.1, 0.270, 0.0, 0, 0.04))
        self.assertTrue(wait_for_full(0.270, 0.270, 0.9, 8, 0.04))

    def test_frozen_arrivals_are_causal_and_lossless(self):
        from phase4.shadow import Schedule

        with self.assertRaises(ValueError):
            Schedule((0.21, 0.20))
        with self.assertRaises(ValueError):
            Schedule((0.2, float("nan")))
        arrivals = Schedule(tuple(0.43 + 0.12 * (i // 3) for i in range(85)))
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        with patch.object(time, "monotonic", loop.time):
            for label in ("joint7", "choose40"):
                for phase in (0, 4, 13, 23, 29):
                    metrics = loop.run_until_complete(
                        simulate(
                            phase,
                            "stream7",
                            0,
                            (0.33, 0.22),
                            ACTIVE_RESERVE,
                            REPLACE_RESERVE,
                            0,
                            "normal",
                            tune=lambda runner, label=label: install(label, runner),
                            trace=arrivals,
                        )
                    )
                    self.assertEqual(metrics["late"], 0)
                    self.assertEqual(metrics["stalls_ms"], 0)

    def test_clock_replay_includes_partial_first_chunk_and_all_pcm(self):
        # simulate rejects holes, duplicates, leading speech in a prefix or
        # an incomplete final chunk by comparing every source sample.
        loop = VirtualLoop()
        self.addCleanup(loop.close)
        with patch.object(time, "monotonic", loop.time):
            for phase in (0, 3, 9, 15, 22, 29):
                for challenge in ("normal", "receipt", "gpu", "provider", "wire80"):
                    policies = []

                    def apply(runner, policies=policies):
                        policies.append(install("paced7", runner))

                    row = loop.run_until_complete(
                        simulate(
                            phase,
                            "stream7",
                            120,
                            (0.356, 0.230),
                            ACTIVE_RESERVE,
                            REPLACE_RESERVE,
                            0.040,
                            challenge,
                            tune=apply,
                        )
                    )
                    self.assertEqual(row["stalls_ms"], 0, (phase, challenge))
                    if challenge == "receipt":
                        self.assertFalse(policies[0].chosen)
                    elif phase == 9 and challenge == "normal":
                        self.assertEqual(policies[0].chosen[-1][1], 8)
                        self.assertEqual(row["wait_ms"], 1600)


class OpeningTests(unittest.TestCase):
    def test_encoded_silence_is_scoped_and_decodes_across_a_divergence(self):
        import json
        from dataclasses import replace

        from realtime.contracts import HEIGHT, WIDTH, AudioChunk
        from realtime.streaming import GeneratedBatch
        from research.chertavatar.phase2.codec_probe import decoded
        from research.chertavatar.phase2.stream import Paired

        from phase4.encoded import Cached, Writer, encode

        writer = Writer()
        owner = object()
        blocks = []
        full = b""
        pos = 0
        future = np.zeros(7 * FS, np.int16)
        state = None
        for n in (25, 16, 16):
            a = AudioChunk(
                "idle", 0, pos * FS, np.zeros(n * FS, np.int16), n * FS, future
            )
            x = np.full((n, HEIGHT, WIDTH, 3), pos + 64, np.uint8)
            code = writer.add(GeneratedBatch(a, x, 0.13))
            entry = Cached(replace(a, epoch=7), x, 0.003, owner, code)
            item = Paired(entry, 0, 0)
            if pos:
                with self.assertRaises(ValueError):
                    encode(item, None, True, "stream7")
                with self.assertRaises(ValueError):
                    encode(
                        replace(item, batch=replace(entry, owner=object())),
                        state,
                        True,
                        "stream7",
                    )
            packet, state = encode(item, state, True, "stream7")
            end = 4 + int.from_bytes(packet[:4], "big")
            header = json.loads(packet[4:end])
            self.assertEqual(
                (header["epoch"], header["ms"], header["audioSize"]), (7, 3, 0)
            )
            self.assertEqual(packet[end:], code.payload)
            blocks.append((state, packet[end:]))
            full += packet[end:]
            pos += n
            active = a.lookahead.copy()
            active[-1] = 4
            with self.assertRaises(ValueError):
                writer.add(
                    GeneratedBatch(
                        replace(a, sample_start=pos * FS, lookahead=active), x, 0.1
                    )
                )
        self.assertEqual(len(list(decoded(full))), 57)
        speech = GeneratedBatch(
            AudioChunk(
                "reply", 9, 41 * FS, np.ones(16 * FS, np.int16), 16 * FS, future
            ),
            np.full_like(x, 172),
            0.15,
        )
        packet, _ = encode(Paired(speech, 0, 16 * FS), blocks[1][0], True, "stream7")
        h = 4 + int.from_bytes(packet[:4], "big")
        frames = packet[h + json.loads(packet[4:h])["audioSize"] :]
        # A changed branch must restart at an independently decodable picture.
        self.assertEqual(len(list(decoded(frames))), 16)
        expected = list(decoded(blocks[0][1] + blocks[1][1] + frames))
        self.assertEqual(len(expected), 57)
        self.assertGreater(expected[-1].mean(), 160)


class OpeningTest(unittest.TestCase):
    def setUp(self):
        from phase4.opening_sim import Opening

        self.gate = Opening(3, True)
        self.call = c = Call(None, "stream7", True, None, None)
        self.runner = r = c.runner
        self.gate(r)
        c.sent = 73
        r.sent = Edge(23, c.sent * FS)
        self.s = np.arange(1, 39 * FS + 1, dtype=np.int16)
        self.epoch = c.buffer.begin("reply")
        self.assertTrue(c.buffer.append("reply", self.epoch, self.s[: 20 * FS]))
        self.now = 6.0
        clock = patch.object(time, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def receipt(self, end):
        for k in range(end - 17, end + 1):
            self.now += 0.04
            self.call.progress(k)

    def test_first_uses_arrived_lookahead_and_restores_seven(self):
        self.receipt(50)
        c, r = self.call, self.runner
        e, speak, prefix = r._plan()
        self.assertTrue(speak)
        self.assertEqual((r.look, prefix, self.gate.attempts), (4, 0, 1))
        a, pos, size = preview(c.buffer, e, r.look, speak, prefix)
        self.assertEqual((pos, size), (0, 16 * FS))
        np.testing.assert_array_equal(a.lookahead, self.s[16 * FS : 20 * FS])
        self.assertEqual(c.buffer.position, 0)
        self.assertTrue(c.buffer.append("reply", self.epoch, self.s[20 * FS :]))
        r._plan()
        self.assertEqual(r.look, 7)

    def test_tight_edge_or_old_receipt_skips_cut(self):
        self.receipt(60)
        self.runner._plan()
        self.assertEqual(self.gate.attempts, 0)
        self.assertEqual(self.runner.look, 7)
        self.runner.sent = Edge(26, 89 * FS)
        self.now += 0.1
        self.runner._plan()
        self.assertEqual(self.gate.attempts, 0)
        self.assertEqual(self.runner.look, 7)
