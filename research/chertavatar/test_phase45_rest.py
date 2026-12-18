import unittest
import numpy as np

from phase45 import rest

try:
    import torch
except ImportError:
    torch = None


class Contrast(unittest.TestCase):
    def test_future_word_prevents_update(self):
        pcm = np.zeros((23, 1920), np.int16)
        for profile in ["quiet", "onset", "speaking"]:
            for key in rest.POLICIES:
                for at in (0, 16, 22):
                    p = pcm.copy()
                    p[at, -1] = -32768
                    _, w = rest.gate(key, p, profile)
                    self.assertFalse(w.any())
                zone, w = rest.gate(key, pcm, profile)
                self.assertEqual(zone, "aboveCue" if key == "displace" else "mouthCue")
                self.assertEqual(
                    w.sum(), 4 * sum(rest.POLICIES[key]) if profile == "quiet" else 0
                )

    @unittest.skipIf(torch is None, "need torch")
    def test_opposite_direction(self):
        a = torch.ones(3, dtype=torch.bfloat16)
        b = torch.tensor([2, float("nan"), 2], dtype=torch.bfloat16)
        c = rest.blend(a, b, torch.tensor([0.5, 0.0, -0.5]))
        self.assertEqual(c.tolist(), [1.5, 1.0, 0.5])

    @unittest.skipIf(torch is None, "need torch")
    def test_swap_keeps_auxiliary_read(self):
        from types import SimpleNamespace as Item

        probe = rest.reader("cpu")
        active = list(torch.arange(48 * 4 * 4).unbind())
        bank = Item(active=active, switches=0, profile="speaking", source={"quiet": []})
        model = Item(
            transformer_blocks=[
                Item(attn2=Item(k_norm=torch.nn.Identity(), attention_function=None))
                for _ in range(48)
            ]
        )
        with probe.install(model, bank, 1):
            self.assertTrue(
                callable(model.transformer_blocks[28].attn2.attention_function)
            )
        bank.switches, bank.profile = 1, "quiet"
        for tensor in active:
            tensor.zero_()
        with probe.install(model, bank, 1):
            k, v = probe.bound_rows[1, 28]
            self.assertEqual((int(k), int(v)), (449, 453))
        with self.assertRaises(ValueError):
            with probe.install(model, bank, 2):
                pass
