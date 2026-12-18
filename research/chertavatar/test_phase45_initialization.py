import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from phase45 import initialization as init
from phase45.horizon import count, sample
from phase45.inspect_light import markers, nearest


@unittest.skipIf(torch is None, "Requires torch")
class NoiseProjection(unittest.TestCase):
    def test_axes(self):
        x = torch.randn(4, 192, 128, generator=torch.Generator().manual_seed(8))
        checker = (1 - 2 * (torch.arange(192) % 2)).view(1, -1, 1)
        for source, other, label in ((1, checker, "center"), (checker, 1, "stripe")):
            y, s = init.remove(x, label + "100")
            u, t = init.remove(x, label + "50")
            self.assertLess((y * source).mean(1).abs().max().item(), 2e-7)
            torch.testing.assert_close((y * other).mean(1), (x * other).mean(1))
            torch.testing.assert_close(u, (y + x) * 0.5)
            torch.testing.assert_close(s, t)
            torch.testing.assert_close(s, (x - y).square().mean((1, 2)).sqrt())
            a = x.clone()
            a[2:] *= 9
            self.assertTrue(torch.equal(init.remove(a, label + "50")[0][:2], u[:2]))
            self.assertEqual(
                init.remove(x.bfloat16(), label + "100")[0].dtype, torch.bfloat16
            )
        self.assertRaises(ValueError, init.remove, x[:, 1:], "center50")

    def test_consistent_replay(self):
        z = torch.randn(1, 2304, 128, generator=torch.Generator().manual_seed(9))
        worker = SimpleNamespace(
            noise_video_state=lambda **_: (SimpleNamespace(latent=z.clone()), None)
        )
        with patch.dict("sys.modules", {"history": SimpleNamespace(worker=worker)}):
            edit = init.Start("center100")
            initial = worker.noise_video_state
            with edit.during(True):
                one, two = [
                    worker.noise_video_state(conditionings=[])[0].latent
                    for _ in range(2)
                ]
            self.assertIs(worker.noise_video_state, initial)
            self.assertTrue(torch.equal(one, two))
            self.assertTrue(torch.equal(one[:, :-768], z[:, :-768]))
            self.assertFalse(torch.equal(one[:, -768:], z[:, -768:]))
            self.assertEqual(edit.info()["actions"], 4)
            edit.reset(None)
            with self.assertRaises(AssertionError), edit.during(True):
                worker.noise_video_state(conditionings=[])
                z[:, -768:].neg_()
                worker.noise_video_state(conditionings=[])
            self.assertIs(worker.noise_video_state, initial)


class Preview(unittest.TestCase):
    def test_dense_and_sparse(self):
        n = count(1800)
        y = np.ones((2, n * 32))
        y[0, 2112] = 0
        y[1, 4579] = 0.1
        pairs = markers(y, n)
        self.assertEqual(pairs[0][0], 0)
        self.assertEqual(pairs[-1][0], 44999)
        self.assertEqual(
            {m for _, z in pairs for m in z},
            {"Original minimum", "Original jump", "Guard minimum", "Guard jump"},
        )
        for i in (0, 1, 10, 25, 56, n - 2, n - 1):
            for j in range(32):
                t = 32 * i + j
                v = nearest(t, n)
                self.assertIn(v % 32, sample(v // 32, n))
                self.assertLessEqual(abs(t - v), 4)
        self.assertRaises(ValueError, nearest, -1, n)
        self.assertRaises(ValueError, markers, y[:, :-2], n)
