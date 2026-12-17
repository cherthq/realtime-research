import gc
import unittest
from dataclasses import dataclass
from importlib.util import find_spec

from phase45 import trigger


@dataclass(frozen=True)
class Point:
    value: int


class Support(unittest.TestCase):
    @unittest.skipUnless(find_spec("pandas"), "pandas required")
    def test_thresholds(self):
        from phase45.trigger_report import eligible
        import pandas as pd

        q = pd.DataFrame(
            [
                dict(
                    arm=a,
                    black=0,
                    dark=0,
                    jumps=0,
                    repeats=0,
                    altered_control=17,
                    movement_change=0,
                    weight=4,
                )
                for a in trigger.ARMS
            ]
        )
        self.assertIsNone(eligible(q)[1])
        q.loc[q.arm.isin(trigger.HOLDS), "altered_control"] = 5
        q.loc[q.arm == "pulse", "jumps"] = 1
        self.assertEqual(eligible(q)[1], "keep4")
        q.loc[q.arm == "keep4", "dark"] = 1
        self.assertEqual(eligible(q)[1], "keep8")

    def test_private_checkpoints(self):
        store = trigger.Archive()
        earlier = Point(1)
        same = Point(1)
        store.remember(earlier, 3)
        with self.assertRaises(ValueError):
            store.at(same)
        store.remember(same, 5)
        self.assertEqual(store.at(earlier), 3)
        self.assertEqual(store.at(same), 5)
        del same
        gc.collect()
        self.assertEqual(len(store.store), 1)
        del earlier
        gc.collect()
        self.assertFalse(store.store)


@unittest.skipUnless(find_spec("torch"), "Tensor checks run in the model environment")
class Eligibility(unittest.TestCase):
    def test_causal_split(self):
        import torch

        q = torch.tensor(
            [
                0.0,
                0.0,
                0.35,
                0,
                0.2,
                0.36,
                0.34,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0.4,
                0.1,
                0.1,
                0.1,
            ]
        )
        for span in [0, 4, 8, 16]:
            zero = torch.tensor(0, dtype=torch.int32)
            all_masks, end = trigger.eligibility(q, zero, span)
            for i in range(1, len(q)):
                left, at = trigger.eligibility(q[:i], zero, span)
                frozen = at.clone()
                right, last = trigger.eligibility(q[i:], at, span)
                self.assertTrue(torch.equal(torch.cat([left, right]), all_masks))
                self.assertEqual(end, last)
                self.assertEqual(frozen, at)
            self.assertEqual(
                all_masks.tolist(),
                [
                    bool((q[max(0, i - span) : i + 1] >= 0.35).any())
                    for i in range(len(q))
                ],
            )

    def test_gate_and_expiry(self):
        import torch

        a = torch.tensor([-1.0, 1.0]).view(1, 2, 1).repeat(4, 1, 2)
        x = a[:2] + 0.30
        y = x.clone()
        y[1] += 0.12
        screen = trigger.Timed(a, "keep4")
        screen.reset(a)
        self.assertIsNone(screen(2, 0, x))
        h = screen(3, 0, y)
        self.assertTrue(torch.equal(h[:1], x[:1]))
        self.assertLess(h[1].mean(), y[1].mean())
        for _ in range(2):
            screen.reset(a)
            self.assertTrue(torch.all(screen(3, 0, x) < x))
        self.assertTrue(torch.equal(screen(3, 0, x), x))
