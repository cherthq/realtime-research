import unittest
from importlib.util import find_spec

from phase45 import trajectory


class TrajectoryTests(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(trajectory.active("trace"), (0, 1, 2))
        self.assertEqual(trajectory.active("terminal"), (2,))
        with self.assertRaises(ValueError):
            trajectory.active("bad")

    @unittest.skipUnless(find_spec("torch"), "tensor test")
    def test_earlier_rows_and_suffix_never_move(self):
        import torch

        sigma = torch.tensor([1, 0.98, 0.91, 0.42, 0])
        clean = torch.full((1, 384, 128), 1.0)
        mask = torch.zeros(1, 960, 130)
        mask[:, 192:576, :128] = 1.0
        for name in trajectory.POLICIES:
            store = trajectory.Path(name)
            old = torch.full_like(mask, 5.0)
            for k in range(4):
                old = store.use(0, k, old, old - 1, sigma, None)
            now = torch.full_like(mask, 5.0)
            for k in range(4):
                old = now - 2
                compare = old.clone()
                now = store.use(1, k, now, old, sigma, clean)
                self.assertTrue(torch.equal(old, compare))
                self.assertTrue(torch.equal(now[mask == 0], old[mask == 0]))
                if k in store.steps:
                    expect = 4 - k if name != "straight" else 1 + 4 * sigma[k + 1]
                    self.assertTrue(
                        torch.allclose(trajectory.prefix(now), clean * expect)
                    )
                else:
                    self.assertTrue(torch.equal(now, old))
            self.assertEqual(store.proof(), [i + 1 for i in store.steps])
            store.seen[0][0, 0, 0] = -1
            with self.assertRaises(ValueError):
                store.proof()
