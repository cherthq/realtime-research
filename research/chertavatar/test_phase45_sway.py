"""Packet-local correctness before changing any long run."""

from dataclasses import dataclass
import unittest

from phase45.sway import DisplayMemory, SWAY, adjust, change


class SwayTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires worker PyTorch")
        self.t = torch
        rng = torch.Generator().manual_seed(4812)
        self.z = torch.randn((1, 128, 8, 12, 16), generator=rng)
        self.mask = torch.rand((12, 16), generator=rng)

    def test_support(self):
        z = self.z
        x = z.clone()
        x[:, :, 6:] *= -1
        y, a = adjust(z, 0, self.mask, "wave50")
        changed, b = adjust(x, 0, self.mask, "wave50")
        self.assertTrue(self.t.equal(y[:, :, :6], changed[:, :, :6]))
        self.assertTrue(self.t.equal(x[:, :, 6:], changed[:, :, 6:]))
        self.assertTrue(self.t.equal(a.fast, b.fast))
        self.assertTrue(self.t.equal(a.history, b.history))
        q, h = adjust(z, 16, self.mask, "wave50", a)
        self.assertTrue(self.t.equal(q[:, :, :6], y[:, :, :6]))
        after, _ = adjust(0.9 * z, 0, self.mask, "wave50", h)
        self.assertTrue(self.t.equal(after[:, :, :4], q[:, :, 4:]))
        self.assertTrue(self.t.equal(adjust(z, 0, self.mask, "identity")[0], z))
        with self.assertRaises(ValueError):
            adjust(z, 16, self.mask, "slow50", a)

    def test_bounded(self):
        x = self.z[0, :, 0]
        other = -5 * x
        _, _, edit = change(x, other, -other, self.mask, SWAY["wave50"])
        self.assertLessEqual(edit.square().mean(), 0.05**2 * x.square().mean())
        self.assertLess(edit.mean((-2, -1)).abs().max(), 1e-5)
        _, _, fixed = change(x, x, x, self.mask, SWAY["wave50"])
        self.assertEqual(fixed.abs().max(), 0)

    def test_cancel_and_restore(self):
        @dataclass(frozen=True)
        class Cursor:
            pos: int = 0
            decoder_context: object = None

        class Worker:
            cursor = Cursor()

            def render(self, observed, epoch, profile, *, stop):
                y = self.filter(observed, self.cursor.pos, "wave50")
                self.cursor = Cursor(16 - self.cursor.pos)
                if stop:
                    raise RuntimeError("stop")
                return y

            def restore(self, cursor):
                self.cursor = cursor

        class Trial(DisplayMemory, Worker):
            pass

        r = Trial()
        r.mask = self.mask
        r.render(self.z, 1, None)
        saved = r.cursor
        with self.assertRaisesRegex(RuntimeError, "stop"):
            r.render(self.z, 1, None, stop=True)
        self.assertIs(saved, r.cursor)
        normal = r.render(self.z, 1, None)
        r.restore(saved)
        alternative = r.render(-self.z, 2, None)
        self.assertFalse(self.t.equal(normal, alternative))
        r.restore(saved)
        self.assertTrue(self.t.equal(normal, r.render(self.z, 2, None)))
