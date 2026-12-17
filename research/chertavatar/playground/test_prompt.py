"""Prompt replay tests use no speech provider or GPU."""

import io
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from types import SimpleNamespace
from unittest.mock import patch

from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import ResponseBuffer

from prompt import (
    FRAME,
    RATE,
    DeadlineTimeline,
    PacedClip,
    PromptCall,
    breakdown,
    mux,
    prepare_prompt,
)
from protocol import MODELS, PROMPT_MODES


class SharedPolicyTests(unittest.TestCase):
    def test_native_prompt_renderers_share_deadline_policy(self):
        self.assertNotIn("deadline", MODELS)
        self.assertEqual(PROMPT_MODES, set(MODELS) - {"prior"})
        for mode in PROMPT_MODES:
            with self.subTest(mode=mode):
                call = PromptCall(mode, None, None, np.zeros(960, "<i2"))
                line = call.runner.timeline
                self.assertIsInstance(line, DeadlineTimeline)
                self.assertIsInstance(call.continuous_runner.timeline, DeadlineTimeline)
                line.position = 121 * FS
                frames = 32
                line.observe(89, 5.20, 0.65)
                epoch = call.buffer.begin("reply")
                call.buffer.append("reply", epoch, np.ones((frames + 5) * FS, "<i2"))
                with patch("prompt.time.monotonic", return_value=3.6):
                    self.assertTrue(line.defer_idle(call.buffer, (frames + 7) * FS))

    def test_benchmark_control_uses_original_timeline(self):
        call = PromptCall("two", None, None, np.zeros(960, "<i2"), legacy_schedule=True)
        self.assertNotIsInstance(call.runner.timeline, DeadlineTimeline)

    def test_heavy_renderers_use_their_own_cost(self):
        calls = [
            PromptCall(m, None, None, np.zeros(960, "<i2")) for m in ("two", "strict")
        ]
        for call, cost in zip(calls, (0.65, 1.18)):
            line = call.runner.timeline
            line.observe(89, 4.84, cost)
            epoch = call.buffer.begin("reply")
            call.buffer.append("reply", epoch, np.ones(30 * FS, "<i2"))
            with patch("prompt.time.monotonic", return_value=3.6):
                self.assertEqual(
                    line.defer_idle(call.buffer, 39 * FS), call.mode == "two"
                )


class PromptPacketTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_and_checkpoint_packets_reach_the_same_replay_sink(self):
        from video_codec import encode_live

        for mode, frames in (("two", 32), ("stream7", 16), ("paired7", 16)):
            with self.subTest(mode=mode):
                call = PromptCall(mode, None, encode_live, np.zeros(960, "<i2"))
                self.assertEqual(
                    isinstance(call.runner.timeline, DeadlineTimeline), mode == "two"
                )
                audio = SimpleNamespace(
                    epoch=call.buffer.epoch,
                    sample_start=0,
                    pcm=np.zeros(frames * FS, "<i2"),
                    lookahead=np.zeros(7 * FS, "<i2"),
                )
                batch = SimpleNamespace(
                    frames=np.zeros((frames, 384, 512, 3), np.uint8),
                    audio=audio,
                    compute_seconds=0.1,
                )
                if mode == "two":
                    batch.render_started = 1.0
                item = SimpleNamespace(batch=batch, response_start=0, speech_samples=0)
                with patch("video_codec.time.monotonic", return_value=1.15):
                    packet, _ = encode_live(item, None, True, mode)
                    await call.deliver(item, packet, 1.0)
                (block,) = call.blocks
                self.assertEqual(block["frames"], frames)
                self.assertEqual(call.end, frames * FRAME)
                self.assertEqual("cpuStartMs" in block, mode == "two")
                if mode == "two":
                    self.assertEqual(block["cpuStartMs"], 0)
                    self.assertEqual(block["renderStartMs"], -150)


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.line = DeadlineTimeline()
        self.line.position = 121 * FS
        self.buffer = ResponseBuffer()
        self.epoch = self.buffer.begin("reply")
        self.needed = 39 * FS

    def test_wait_only_when_reachable_and_warm(self):
        self.buffer.append("reply", self.epoch, np.ones(30 * FS, "<i2"))
        self.line.observe(25, 4.84, 0.55)
        with patch("prompt.time.monotonic", return_value=3.6):
            self.assertFalse(self.line.defer_idle(self.buffer, self.needed))
            self.line.observe(89, 4.84, 0.65)
            self.assertTrue(self.line.defer_idle(self.buffer, self.needed))
            self.assertEqual(self.buffer.position, 0)
            self.assertEqual(self.line.deferred, {121})
        # Recheck on a stalled audio stream. Fall back to listening.
        with patch("prompt.time.monotonic", return_value=3.8):
            self.assertFalse(self.line.defer_idle(self.buffer, self.needed))
        self.assertEqual(self.line.take(self.buffer)[2], 0)
        self.assertEqual(len(self.buffer.samples), 30 * FS)

    def test_no_unseen_audio_or_optimistic_cost(self):
        self.line.observe(57, 4.84, 0.85)
        self.line.observe(89, 4.84, 0.55)
        with patch("prompt.time.monotonic", return_value=3.6):
            self.assertFalse(self.line.defer_idle(self.buffer, self.needed))
            self.buffer.append("reply", self.epoch, np.ones(30 * FS, "<i2"))
            self.assertFalse(self.line.defer_idle(self.buffer, self.needed))

    def test_wait_then_render_with_original_lookahead(self):
        pcm = np.arange(self.needed, dtype="<i2")
        self.line.observe(89, 4.84, 0.65)
        self.buffer.append("reply", self.epoch, pcm[: 30 * FS])
        with patch("prompt.time.monotonic", return_value=3.6):
            self.assertTrue(self.line.defer_idle(self.buffer, self.needed))
        self.buffer.append("reply", self.epoch, pcm[30 * FS :])
        chunk, offset, size = self.line.take(self.buffer)
        self.assertEqual((offset, size, chunk.sample_start), (0, 32 * FS, 121 * FS))
        np.testing.assert_array_equal(chunk.pcm, pcm[: 32 * FS])
        np.testing.assert_array_equal(chunk.lookahead, pcm[32 * FS :])


class FixedReplyTests(unittest.TestCase):
    def setUp(self):
        self.buffer = ResponseBuffer()

    def test_paced_input_is_exact_and_starts_on_time(self):
        call = SimpleNamespace(
            prompt=np.zeros(2 * 960), buffer=self.buffer, voice_start={}
        )
        pcm = np.arange(2000, dtype="<i2")
        source = PacedClip(call, pcm)
        for _ in range(2):
            source.microphone(bytes(1920))
        self.assertFalse(self.buffer.active)
        source.microphone(bytes(1920))
        self.assertTrue(self.buffer.receiving)
        self.assertEqual(len(self.buffer.samples), 960)
        for _ in range(3):
            source.microphone(bytes(1920))
        self.assertFalse(self.buffer.receiving)
        np.testing.assert_array_equal(self.buffer.samples, pcm)


class PromptTests(unittest.TestCase):
    def test_prompt_trim(self):
        sound = np.zeros(48000, dtype="<i2")
        sound[:5000] = 1000
        self.assertEqual(len(prepare_prompt(sound)), 5760)
        with self.assertRaises(ValueError):
            prepare_prompt(sound * 0)
        with self.assertRaises(ValueError):
            prepare_prompt(np.full(21 * 48000, 1000, dtype="<i2"))

    def test_first_speech_delay(self):
        segments = breakdown(2, 2.5, 3.1, 0.6, 3.75, 4)
        self.assertAlmostEqual(sum(segments.values()), 2000)
        self.assertAlmostEqual(segments["render"], 600)
        self.assertAlmostEqual(segments["vm"], 50)
        self.assertIsNone(breakdown(2, 1.5, 2, 0.6, 2.8, 3))

    def test_video_and_audio_retain_gap(self):
        data = bytearray()
        for _ in range(2):
            codec = av.CodecContext.create("libx264", "w")
            codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv420p"
            codec.time_base = Fraction(1, 25)
            codec.options = {"tune": "zerolatency", "profile": "baseline"}
            for i in range(10):
                frame = av.VideoFrame.from_ndarray(
                    np.full((64, 64, 3), i * 25, np.uint8), format="rgb24"
                )
                frame.pts = i
                for packet in codec.encode(frame):
                    data.extend(bytes(packet))
        ticks = [i * FRAME + (0 if i < 10 else RATE // 5) for i in range(20)]
        samples = np.zeros(RATE, np.float32)
        samples[: RATE // 4] = 0.2
        samples[-RATE // 4 :] = -0.2
        movie = mux(bytes(data), ticks, samples)
        with av.open(io.BytesIO(movie)) as f:
            frames = list(f.decode(video=0))
            self.assertEqual([round(frame.time * RATE) for frame in frames], ticks)
        with av.open(io.BytesIO(movie)) as f:
            wave = np.concatenate([x.to_ndarray().ravel() for x in f.decode(audio=0)])
            self.assertGreater(wave[3000:4000].mean(), 0.1)
            self.assertLess(wave[19000:20000].mean(), -0.1)
            self.assertLess(np.abs(wave[11000:12000]).max(), 0.001)
