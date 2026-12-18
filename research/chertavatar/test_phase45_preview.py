import unittest

import numpy as np

from phase45.preview import score, prefer, replace, commit, retry


class ActualViolation(unittest.TestCase):
    def test_no_reaction_to_normal_lighting(self):
        for level, breach in [
            (0, True),
            (0.49, True),
            (0.5, False),
            (0.62, False),
            (1.5, False),
            (1.51, True),
        ]:
            y = np.full(16, 100.0)
            y[11] = level * 100
            risk, _, count = score(y, 100.0)
            self.assertEqual(retry("limit_mean", risk, count), breach)
            self.assertEqual(retry("limit_shift", risk, count), breach)
            self.assertTrue(retry("double", risk, count))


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
        raw = torch.zeros(1, 128, 4, 12, 16)
        edited = torch.ones(1, 128, 2, 12, 16)
        commit(raw, slice(6, 8), edited)
        self.assertFalse(raw[:, :, :2].any())
        self.assertTrue(torch.equal(raw[:, :, 2:], edited))
        commit(raw, slice(4, 6), edited * 2)
        self.assertTrue(torch.equal(raw[:, :, :2], edited * 2))
        self.assertTrue(torch.equal(raw[:, :, 2:], edited))
        with self.assertRaises(ValueError):
            commit(raw, slice(2, 4), edited)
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
