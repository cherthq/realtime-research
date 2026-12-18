import unittest
from types import SimpleNamespace

import numpy as np
from phase45.cut_epoch import FS, HALF, boundary, tail, update

try:
    import torch
except ImportError:
    torch = None


class Delivered(unittest.TestCase):
    def test_commit(self):
        session = object()
        for start in (153, 169):
            edge = SimpleNamespace(position=(start + 16) * FS, token=10)
            blocks = [dict(motion=range(16), start=start, at=8177, speechSamples=100)]
            sig = boundary(session, edge, 2, blocks, 8344)
            self.assertEqual(sig.heard, 334)
            self.assertEqual(sig.matches(session, edge, 2), start == 169)
            self.assertFalse(
                sig.matches(
                    session, SimpleNamespace(position=edge.position, token=11), 2
                )
            )
            self.assertFalse(sig.matches(session, edge, 3))
            self.assertFalse(sig.matches(object(), edge, 2))
            self.assertFalse(boundary(session, edge, 2, blocks, 8000).eligible)
            self.assertFalse(
                boundary(session, edge, 2, blocks, 8177 + HALF // 2).eligible
            )
            with self.assertRaises(ValueError):
                boundary(session, edge, 2, [dict(blocks[0], start=1)], 8222)
            self.assertFalse(
                boundary(
                    session, edge, 2, [dict(blocks[0], speechSamples=0)], 8222
                ).eligible
            )

    def test_cut_keeps_prefix(self):
        for heard in (0, 334, HALF - 2):
            old = np.full(HALF * 2, 3, np.int16)
            x = tail(old, heard)
            self.assertEqual(len(x), 39 * FS)
            self.assertEqual(x.sum(), 3 * (HALF + heard))
            self.assertTrue(np.all(x[: HALF + heard] == 3))
            self.assertFalse(x[HALF + heard :].any())
            self.assertTrue(np.all(old == 3))
        for bad in (-1, HALF):
            self.assertRaises(ValueError, tail, old, bad)

    @unittest.skipIf(torch is None, "torch required")
    def test_shared_state_not_mutated(self):
        v = object()
        a = torch.ones((1, 3, 32, 2))
        old = np.ones(HALF * 2, np.int16)
        h = (1, 2, 3, old, object(), (v, a), object())
        seen = []

        def project(x):
            seen.append(x)
            return torch.zeros((1, 3, 16, 2))

        y = update(h, 376, project)
        self.assertIs(y[5][0], v)
        self.assertIs(y[-1], h[-1])
        self.assertTrue(torch.all(a == 1))
        self.assertTrue(torch.all(y[5][1][:, :, :16] == 1))
        self.assertFalse(y[5][1][:, :, 16:].any())
        np.testing.assert_array_equal(seen[0][: 2 * HALF], y[3])
        self.assertFalse(seen[0][HALF + 376 :].any())
        np.testing.assert_array_equal(old, np.ones_like(old))
