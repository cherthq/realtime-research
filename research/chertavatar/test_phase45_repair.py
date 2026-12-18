import unittest

import numpy as np

from phase45.repair import (
    CUTS,
    FS,
    audio_slots,
    back,
    interval,
    prefix_input,
    waveform,
    graft,
)

try:
    import torch
except ImportError:
    torch = None


class Remedies(unittest.TestCase):
    def test_timing(self):
        x = np.ones(39 * FS, dtype=np.int16)
        for ms in CUTS:
            front = prefix_input(waveform(x, ms, "recode"))
            self.assertEqual(int(front.sum()), ms * 48)
            self.assertEqual(len(front), len(x))
            self.assertEqual(waveform(x, ms, "flush").sum(), 16 * FS)
            self.assertEqual(waveform(x, ms, "late").sum(), 16 * FS + (ms + 120) * 48)
            self.assertEqual(interval(ms, "tail")[0], (ms + 39) // 40)
            self.assertEqual(interval(ms, "shift")[1], 16 - (ms + 39) // 40)
            self.assertEqual(interval(ms, "oracle"), (0, 16))
        self.assertTrue(x.all())
        with self.assertRaises(ValueError):
            waveform(x, 120, "no")
        with self.assertRaises(ValueError):
            interval(16, "tail")

    @unittest.skipIf(torch is None, "Requires torch")
    def test_partial_copy(self):
        kv = {
            (step, k): (torch.zeros(1, 16, 3), torch.zeros(1, 16, 4))
            for step in range(4)
            for k in range(8)
        }
        bank = {k: tuple(t + 1 for t in pair) for k, pair in audio_slots(kv).items()}
        for ms in CUTS:
            for which in ("tail", "all", "shift", "oracle"):
                cut = graft(kv, bank, ms, which)
                a, b = interval(ms, which)
                for k, pair in cut.items():
                    if k in bank:
                        for v in pair:
                            self.assertTrue(
                                torch.equal(v[:, a:b], torch.ones_like(v[:, a:b]))
                            )
                            self.assertEqual(v.sum(), (b - a) * v.shape[2])
                    else:
                        self.assertIs(pair, kv[k])
                self.assertFalse(any(t.any() for pair in kv.values() for t in pair))
        with self.assertRaises(ValueError):
            graft(kv, {}, 120, "tail")

    @unittest.skipIf(torch is None, "Requires torch")
    def test_late_and_archive(self):
        x = np.ones(39 * FS, dtype=np.int16)
        orig = torch.ones(1, 1, 32, 1)
        state = (0, 0, None, x[: 32 * FS], None, (object(), orig), None)

        def encode(pcm):
            return torch.full((1, 1, 16, 1), float(pcm.sum() - 16 * FS) / 48)

        for k, t in (("late", 425), ("archive", 305), ("recode", 305), ("flush", 0)):
            new = back(state, x, 305, k, encode)
            self.assertTrue((new[5][1][:, :, :16] == 1).all())
            self.assertTrue((new[5][1][:, :, 16:] == t).all())
            self.assertEqual(
                new[3].sum(), 32 * FS if k == "archive" else 16 * FS + 305 * 48
            )
            self.assertIs(new[5][0], state[5][0])
            self.assertTrue((orig == 1).all())


if __name__ == "__main__":
    unittest.main()
