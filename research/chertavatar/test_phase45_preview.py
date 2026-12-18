import unittest
import numpy as np

from phase45.preview import score, prefer, replace


class DecoderPreviewTest(unittest.TestCase):
    def test_scale_and_decision(self):
        light = np.full(16, 100)
        self.assertEqual(score(light, 100), (1, 0, 0))
        dark = score(light * 0.45, 100)
        bright = score(light * 1.8, 100)
        self.assertTrue(prefer(dark, score(light, 100)))
        self.assertTrue(prefer(bright, score(light * 1.2, 100)))
        self.assertFalse(prefer(dark, (2.19, 0, 16)))
        self.assertFalse(prefer(dark, score(np.tile([80, 110], 8), 100)))
        self.assertFalse(prefer(score(light * 0.52, 100), bright))
        self.assertFalse(prefer(score(light, 100), dark))
        with self.assertRaises(ValueError):
            score(np.ones(32), 100)

    def test_channel_correction(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires worker PyTorch")
        base = torch.zeros(1, 1, 128)
        x = torch.zeros(1, 128, 2, 12, 16)
        x[:, 0, 0] = 12
        first = x.clone()
        source = (base, torch.ones(()))
        y = replace(x, source, "inspect68")
        z = replace(x, source, "rotated80")
        self.assertTrue(torch.equal(x, first))
        self.assertTrue(torch.equal(y[:, :, 1], x[:, :, 1]))
        self.assertTrue(0 < y[0, 0, 0, 0, 0] < 2)
        self.assertTrue(torch.equal(x[:, 0], z[:, 0]))
        self.assertTrue(torch.equal((x - y).roll(17, 1), x - z))
