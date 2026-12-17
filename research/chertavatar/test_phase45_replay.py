"""Public tests for the checkpoint, causal controls and cost study."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phase45.exposure import RULES, Guard, compute, norm, spatial
from phase45.factor import cells, exchange
from phase45.outcomes import score
from phase45.rescue import read, sections
from phase45.work import reduce

try:
    import torch
except ImportError:
    torch = None


class Outcome(unittest.TestCase):
    def test_calibrated_across_boundary(self):
        r = {
            "light": [60] * 31 + [0],
            "move": [0] + [3] * 31,
            "start": 104,
            "arm": "rare",
            "i": 104,
            "strength": 0,
            "score": 0,
            "exact": 1,
            "actions": 0,
            "ms": 12,
        }
        t = dict(r, i=105, light=[1, 30] + [50] * 30, actions=1, exact=0)
        y = score([r, t], 90)
        self.assertEqual(
            (y["dark_ticks"], y["black_ticks"], y["dark_events"]), (3, 2, 1)
        )
        self.assertEqual((y["first_action"], y["repeated_pairs"]), (105, 1))
        with self.assertRaises(ValueError):
            score([dict(r, exact=0)], 90)
        with self.assertRaises(ValueError):
            score([r, t], np.nan)


class Recovery(unittest.TestCase):
    def test_factorial(self):
        out = cells(107, [32, 57, 82], -5)
        self.assertEqual(len(out), 20)
        self.assertEqual(len({(i, j) for i, j, s in out if i == j and s == 107}), 4)
        with self.assertRaises(ValueError):
            cells(107, [32, 56], -5)
        with self.assertRaises(ValueError):
            cells(107, [32, 57], 25)
        self.assertEqual(
            exchange(tuple(range(7)), list(range(7, 14))), (0, 1, 9, 3, 4, 5, 6)
        )

    def test_measurement_completeness(self):
        self.assertEqual(sections(["4:6", "1:4"], 10), [(1, 4), (4, 6)])
        with self.assertRaises(ValueError):
            sections(["4:6", "2:5"], 10)
        with self.assertRaises(ValueError):
            sections(["8:10"], 10)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "complete.json").write_text('{"samples":2}')
            (root / "protocol.json").write_text('{"ranges":[[5,7]],"arms":["plain"]}')
            rec = {
                "start": 5,
                "i": 5,
                "arm": "plain",
                "light": [1] * 32,
                "move": [1] * 32,
            }
            path = root / "scores.jsonl"
            path.write_text((json.dumps(rec) + "\n") * 2)
            with self.assertRaises(ValueError):
                read(root)
            path.write_text(json.dumps(rec) + "\n" + json.dumps({**rec, "i": 6}))
            self.assertEqual(len(read(root)[1]), 2)

    def test_minimum_operations(self):
        rows = [
            (i, j, d, 4096, 16384)
            for i in range(48)
            for j in range(2)
            for d in [2304, 768, 768, 768]
        ]
        results = list(reduce(rows, 4, 1))
        low = sum(z["optimistic_ms"] for z in results)
        self.assertTrue(19 < low < 21)
        with self.assertRaises(ValueError):
            list(reduce(rows[1:], 4, 1))
        with self.assertRaises(ValueError):
            list(reduce([(i, j, 100, k, m) for i, j, d, k, m in rows], 4, 1))


@unittest.skipIf(torch is None, "Optional renderer package")
class Exposure(unittest.TestCase):
    def setUp(self):
        values = np.random.default_rng(5).normal(size=(4, 192, 128)).astype(np.float32)
        self.anchor = torch.from_numpy(values)
        self.prior = self.anchor[-1:]
        self.base = norm(self.anchor)

    def test_no_action_and_restore(self):
        clean = self.anchor.clone().bfloat16()
        g = Guard(self.anchor, "estimate")
        self.assertEqual(g.info()["actions"], 0)
        g.reset(self.anchor)
        self.assertIsNone(g(1, 0, clean))
        self.assertTrue(torch.equal(g(2, 0, clean), clean))
        self.assertTrue(torch.equal(g(3, 1, clean + 0.8), g(3, 0, clean + 0.8)))
        self.assertEqual(g.info()["actions"], 8)
        g.reset(self.anchor)
        self.assertEqual(g.info()["actions"], 0)

    def test_only_spatial_constant(self):
        y = self.anchor + 1.0
        prev = y.clone()
        actual, _, weight = compute(y, self.prior, self.base, RULES["rare"])
        self.assertTrue(torch.equal(y, prev))
        torch.testing.assert_close(spatial(actual), spatial(y))
        self.assertTrue(torch.all(weight == 1))
        self.assertLess(abs(actual.mean().item()), 0.15)

    def test_future_independence(self):
        for variant in RULES:
            g = Guard(self.anchor, variant)
            g.reset(self.anchor)
            x = self.anchor[:2] + 0.7
            a = g(3, 0, x)
            y = x.clone()
            y[-1] -= 3.0
            b = g(3, 0, y)
            if variant == "plain":
                self.assertIsNone(a)
                self.assertIsNone(b)
            else:
                self.assertTrue(torch.equal(a[:1], b[:1]), variant)
                self.assertFalse(torch.equal(a[-1:], b[-1:]), variant)
