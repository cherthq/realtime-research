"""Prompt replay tests use no speech provider or GPU."""

import io
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from prompt import FRAME, RATE, breakdown, mux, prepare_prompt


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
