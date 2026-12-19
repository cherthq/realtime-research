import unittest

import numpy as np

from phase45.gamut import bounds, Local, outside

try:
    import torch
except ImportError:
    torch = None


class PatchLocal(unittest.TestCase):
    def test_floats(self):
        x = np.zeros((8, 384, 512, 3), dtype=np.uint8)
        x[..., 0] = 255
        self.assertEqual(bounds(x).tolist(), [-255, 255, 0, 255, -255, 0])

    @unittest.skipIf(torch is None, "requires torch")
    def test_event(self):
        y = torch.full((16, 384, 512, 3), 120, dtype=torch.uint8)
        frames = y[:8].numpy().copy()
        orig = y.clone()
        y[12, 64:96, 32:64, 1] = 248
        flags, s = outside(y, torch.zeros(6))
        self.assertEqual(s.nonzero().tolist(), [[1, 2, 1]])
        self.assertEqual(int(flags.sum()), 64)
        x = torch.randn(4, 192, 128, generator=torch.Generator().manual_seed(4))
        z = x[:2].reshape(2, 12, 16, 128).permute(3, 0, 1, 2)[None].to(torch.bfloat16)
        for name in ("offset100", "local100", "local60"):
            m = Local(x, frames, name)
            self.assertIsNone(m.detect(orig))
            mask = m.detect(y)
            proposal = m.change(z, mask)
            self.assertEqual(
                (proposal != z).any(dim=1).nonzero().tolist(),
                [[0, 1, 2, 9 if name == "offset100" else 1]],
            )
            self.assertFalse(m.accept(y, y, mask, [0, 0, 0], [0, 0, 0], {}))
            self.assertTrue(m.accept(y, orig, mask, [0, 0, 0], [0, 0, 0], {}))
            high = orig + 5
            self.assertFalse(m.accept(y, high, mask, [0, 0, 0], [0, 0, 0], {}))


class CorrectionGate(unittest.TestCase):
    def test_counts(self):
        from phase45.gamut_read import colors

        frames = np.full((32, 384, 512, 3), 100, np.uint8)
        frames[5, 64:96, 32:64, 1] = 248
        self.assertEqual(colors(frames, np.zeros(6)).sum(0).tolist(), [64, 64, 1])

    def test_checks(self):
        import pandas as pd
        from phase45.gamut_read import EARLY
        from phase45.gamut_report import analyze

        rows = []
        for arm in ("plain", "double", "offset100", "local60", "local100"):
            for start, end in EARLY.items():
                edit = start == 283 and arm.startswith("local")
                for i in range(start, end):
                    rows.append(
                        dict(
                            arm=arm,
                            i=i,
                            boundary=start,
                            attempts=2 if arm == "double" else int(edit),
                            accepted=int(edit),
                            front=400,
                            back=320,
                            motion=2.0,
                            exact=int(not edit),
                            green=100 if not edit else 40,
                            peak=4,
                            cells=5 if not edit else 2,
                            excess=42 if not edit else 14,
                            bright=0,
                            dark=0,
                            freeze=0,
                            jumps=0,
                        )
                    )
        data = pd.DataFrame(rows)
        self.assertEqual(analyze(data)[2], "local60")
        data.loc[data.arm == "local60", "front"] = 641
        self.assertEqual(analyze(data)[2], "local100")
        data.loc[data.arm == "local100", "motion"] = 0.5
        self.assertIsNone(analyze(data)[2])
        data.loc[0, "green"] = 91
        with self.assertRaises(ValueError):
            analyze(data)

    def test_reject_false_success(self):
        from phase45.gamut_read import check_actions

        with self.assertRaises(ValueError):
            check_actions(
                dict(
                    arm="local60",
                    actions=2,
                    attempts=1,
                    decisions=[
                        dict(
                            start=0,
                            tried=1,
                            accepted=1,
                            hot=100,
                            remaining=81,
                            local=1,
                            outside_mae=0,
                        ),
                        dict(start=16, tried=0, accepted=0),
                    ],
                )
            )
