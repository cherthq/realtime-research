"""Public tests for the checkpoint, causal controls and cost study."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phase45.colors import feature, shifts, summarize
from phase45.exposure import RULES, Guard, compute, norm, spatial
from phase45.factor import cells, exchange
from phase45.outcomes import score
from phase45.posture import LAGS, pairs, visible
from phase45.rescue import read, sections
from phase45.silence import reference, track
from phase45.timing import align, view
from phase45.work import reduce

try:
    import torch
except ImportError:
    torch = None


class Acoustic(unittest.TestCase):
    def test_earlier_context(self):
        from phase45.sequence import FS

        p = np.arange(FS * 23, dtype=np.int16)
        x = view(p, 0, 2)
        p[21 * FS :] = -7
        np.testing.assert_array_equal(x, view(p, 0, 2))
        np.testing.assert_array_equal(x[: 21 * FS], p[: 21 * FS])
        self.assertFalse(np.any(x[21 * FS :]))
        with self.assertRaises(ValueError):
            view(p[: 20 * FS], 0, 2)

    @unittest.skipIf(torch is None, "Requires optional torch")
    def test_readout(self):
        a = torch.arange(71)[None, None, :, None]
        b = align(a, 2)
        self.assertIs(align(a, 0), a)
        self.assertTrue(torch.equal(b[0, 0, 39:, 0], torch.arange(37, 69)))
        self.assertTrue(torch.equal(b[:, :, :39], a[:, :, :39]))
        with self.assertRaises(ValueError):
            align(a[:, :, :64], 2)

    def test_archived_audio(self):
        p = track(np.full(1920 * 160, 21, np.int16))
        self.assertEqual(len(p), 1920 * (480 * 32 + 7))
        self.assertTrue((p[200 * 32 * 1920 : 250 * 32 * 1920] == 0).all())
        self.assertEqual(p[250 * 32 * 1920], 21)
        self.assertEqual(p[200 * 32 * 1920 - 1], 21)
        with TemporaryDirectory() as name:
            d = Path(name)
            (d / "protocol.json").write_text(
                json.dumps({"runs": [["a", 1]], "audio": "x", "steps": 2})
            )
            (d / "blocks.jsonl").write_text(
                "".join(
                    json.dumps({"i": i, "label": "a-1", "sha": str(i)}) + "\n"
                    for i in range(480)
                )
            )
            self.assertEqual(reference(d, "a", 1)[1][479], "479")
            with self.assertRaises(ValueError):
                reference(d, "a", 2)


class Uniform(unittest.TestCase):
    def test_visible_lags_across_blocks(self):
        frames = {t: t for t in range(2, 700, 8)}
        y = [(i, j) for t, i, ends in pairs(frames.items()) for j in ends.values()]
        expected = [
            (i, i + k)
            for i in frames
            if visible(i)
            for k in LAGS
            if i + k in frames and visible(i + k)
        ]
        self.assertEqual(y, expected)
        with self.assertRaises(ValueError):
            list(pairs([(2, 2), (10, 10), (26, 26)]))


class Select(unittest.TestCase):
    def test_rank_control(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Scoring uses pandas")
        from phase45.selection import choose, rank

        x = pd.DataFrame(
            [
                {
                    "arm": arm,
                    "mode": m,
                    "blocks": n,
                    "boundary": b,
                    "mae50": 1,
                    "matched": n - int(arm not in ("plain", "rare", "wrong")),
                    "black_ticks": int(arm == "plain" and b == 104),
                    "dark_ticks": int(arm == "plain" and b == 104),
                    "jump_ticks": 0,
                    "repeated_pairs": 0,
                    "weight": 1,
                }
                for m in ("fast", "whole")
                for arm in RULES
                for b, n in [(4, 6), (56, 11), (104, 12)]
            ]
        )
        self.assertEqual(choose(rank(x)), "rare")
        with self.assertRaises(ValueError):
            rank(x.iloc[1:])
        x.loc[x.boundary == 104, "dark_ticks"] = 1
        self.assertIsNone(choose(rank(x)))


class Colour(unittest.TestCase):
    def test_hue_versus_brightness(self):
        x = np.full((102, 8, 8, 3), 64, dtype=np.uint8)
        x[100] += 30
        x[101, :, :, 0] = 128
        f = shifts(feature(x))
        self.assertEqual(f[100, 2], 30)
        self.assertEqual(f[100, 4], 0)
        self.assertGreater(f[101, 4], 16)
        self.assertEqual(summarize("source", f)["cast_above_12"], 1)
        with self.assertRaises(ValueError):
            shifts(f[:99])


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
