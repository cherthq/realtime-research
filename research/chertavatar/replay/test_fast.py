"""Run under the renderer interpreter with no CUDA device and no model load."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import phase1_fast
import torch
from phase1_fast import FS, QuietBank, policy


class FastTests(unittest.TestCase):
    def test_mask(self):
        raw = np.zeros((39, FS), dtype=np.int16)
        self.assertEqual(policy(raw.ravel(), "hard"), (1, 1, 1, 1))
        raw[17] = 5000
        self.assertEqual(policy(raw.ravel(), "light"), (1, 0.25, 0, 0.25))
        self.assertEqual(policy(raw.ravel(), "bounded"), (1, 0.5, 0, 0.25))
        raw[2] = 5000
        self.assertEqual(policy(raw.ravel(), "bounded"), (0, 1, 0, 0.25))
        raw[:32] = 5000
        self.assertEqual(policy(raw.ravel(), "light"), (0, 0, 0, 0))
        with self.assertRaises(AssertionError):
            policy(raw[:-1].ravel(), "light")

    def prepare(self, unit_size):
        def attention(q, k, v, heads, mask):
            return q + k + v

        self.fn = attention

        def obj():
            return SimpleNamespace(attention_function=attention)

        self.layers = [
            SimpleNamespace(attn2=obj(), audio_attn2=obj()) for _ in range(32)
        ]
        model = SimpleNamespace(transformer_blocks=self.layers)
        b = SimpleNamespace(
            modules=SimpleNamespace(transformer=SimpleNamespace(velocity_model=model))
        )
        self.bank = QuietBank(b)
        with self.bank.install():
            for layer in self.layers[16:]:
                for attn, unit in [(layer.attn2, unit_size), (layer.audio_attn2, 8)]:
                    for step in (0, 1):
                        attn.attention_function(
                            torch.zeros(1, 4 * unit, 1),
                            torch.tensor(step + 1.0),
                            torch.tensor(3.0),
                            1,
                        )

    def test_cell_isolation(self):
        for width, unit_size in [(512, 192), (640, 300), (768, 432)]:
            with (
                self.subTest(width=width),
                patch("phase1_fast.WIDTH", width),
                patch("phase1_fast.HEIGHT", width * 3 // 4),
            ):
                self.prepare(unit_size)
                self.check_cells(unit_size)

    def check_cells(self, unit_size):
        with self.bank.install((0, 0.25, 1, 0)):
            for layer in self.layers[16:]:
                for obj, unit in [(layer.attn2, unit_size), (layer.audio_attn2, 8)]:
                    for step, n in enumerate([12, 4]):
                        q = torch.arange(n * unit, dtype=torch.float32).reshape(
                            1, -1, 1
                        )
                        result = obj.attention_function(
                            q, torch.tensor(0.0), torch.tensor(0.0), 1
                        )
                        want = q.clone()
                        want[:, -3 * unit : -2 * unit] += 0.25 * (4 + step)
                        want[:, -2 * unit : -unit] += 4 + step
                        self.assertTrue(torch.equal(want, result))
        self.assertTrue(
            all(layer.attn2.attention_function is self.fn for layer in self.layers)
        )

    def test_spatial_cue_leaves_audio_and_history_alone(self):
        unit = (phase1_fast.WIDTH // 32) * (phase1_fast.HEIGHT // 32)
        self.prepare(unit)
        mask = torch.zeros(1, unit, 1)
        mask[:, 0] = 0.5
        with self.bank.install((0, 0, 0, 0.25), video_mask=mask):
            for layer in self.layers[16:]:
                for obj, n in [(layer.attn2, unit), (layer.audio_attn2, 8)]:
                    for step in (0, 1):
                        q = torch.zeros(1, 12 * n, 1)
                        y = obj.attention_function(
                            q, torch.tensor(0.0), torch.tensor(0.0), 1
                        )
                        expected = torch.zeros_like(q)
                        if n == unit:
                            expected[:, 11 * unit] = 0.125 * (4 + step)
                        self.assertTrue(torch.equal(y, expected))

    def test_cleanup_on_failure(self):
        self.prepare((phase1_fast.WIDTH // 32) * (phase1_fast.HEIGHT // 32))
        with (
            self.assertRaisesRegex(RuntimeError, "stop"),
            self.bank.install((1, 0, 0, 0)),
        ):
            raise RuntimeError("stop")
        for layer in self.layers:
            for obj in (layer.attn2, layer.audio_attn2):
                self.assertIs(obj.attention_function, self.fn)


if __name__ == "__main__":
    unittest.main()
