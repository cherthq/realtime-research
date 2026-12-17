"""Offline tests use no private assets, GPU or network."""

import unittest

import numpy as np

from phase45.arrival import Arrivals
from phase45.edges import alignment, edge, reopening
from phase45.events import lock
from phase45.face_report import runs, spans
from phase45.field import EYE, POSTURE, action, fields
from phase45.gate import POLICIES, classify, mask
from phase45.horizon import CHECKS, count, sample
from phase45.movement import observations
from phase45.seams import seam
from phase45.sequence import FS, SOURCES, mix


class Transfer(unittest.TestCase):
    def test_no_lookahead_leak(self):
        limits = []

        def buffered(n):
            limits.append(n)
            return np.ones(n * FS, np.int16)

        a = Arrivals("flow0", 0, buffered)
        x = a.packet()
        self.assertEqual(x.shape, (16 * FS,))
        for i, m in enumerate((0.0, 39.99, 80.0, 400.0)):
            if a.offer(i, m):
                a.packet()
        self.assertEqual(limits, [16, 18, 23])
        self.assertEqual(a.offsets, [0, 0, 2, 7])
        with self.assertRaises(ValueError):
            a.offer(4, 410)
        a = Arrivals("once3", 16, buffered)
        for i, m in enumerate((0.0, 54.0, 104.0, 159.9)):
            a.offer(i, m)
        self.assertEqual(a.offsets, [3, 3, 3, 6])
        a = Arrivals("front0", 16, buffered)
        self.assertEqual(a.first, 7)
        a.offer(0, 0)
        with self.assertRaises(ValueError):
            a.offer(1, -1)

    def test_complete_source(self):
        chunks = [np.full(160 * FS, i + 1, np.int16) for i in range(4)]
        t = mix(chunks)
        self.assertEqual(len(t), (24 * 32 + 7) * FS)
        offset = 0
        for src, gap in zip(chunks, SOURCES, strict=True):
            self.assertFalse(t[offset : offset + gap * FS].any())
            offset += gap * FS
            np.testing.assert_equal(t[offset : offset + len(src)], src)
            offset += len(src)
        self.assertFalse(t[offset:].any())
        with self.assertRaises(ValueError):
            mix(chunks[:-1])
        with self.assertRaises(ValueError):
            mix([chunks[0][1:], *chunks[1:]])

    def test_lag(self):
        t = np.random.default_rng(783).normal(size=100)
        self.assertEqual(alignment(t, np.roll(t, 3))["best_ms"], 120)
        self.assertEqual(alignment(t, np.roll(t, -4))["best_ms"], -160)
        self.assertIsNone(alignment(t, np.ones(100))["best_ms"])

    def test_held_eye_or_mouth_is_visible(self):
        q = np.zeros(100)
        v = np.zeros(100)
        # At offset 12 the first eligible quiet sample (23) is suppressed.
        # It still displays the mouth from 22 for another 40 ms.
        v[22] = 0.2
        self.assertEqual((89 + 12 + 23) % 25, 24)
        a = edge(q, v, 20, 39, 36, 12, 0.08)
        self.assertEqual(a["quiet_usable_ms"], 13 * 40)
        self.assertEqual(a["quiet_open_ms"], 40)
        self.assertEqual(a["sustained_ms"], 0)

    def test_transition(self):
        t = np.ones(100) * 0.18
        t[20:39] = 0
        results = edge(t, t, 20, 39, 36, 37, 0.08)
        for k in (
            "quiet_open_ms",
            "unknown_ms",
            "restart_ms",
            "last_miss",
            "first_miss",
        ):
            self.assertEqual(results[k], 0)
        y = t.copy()
        y[39:43] = 0
        y[23:29] = 0.18
        y[18] = 0
        r = edge(t, y, 20, 39, 36, 37, 0.08)
        self.assertGreaterEqual(r["sustained_ms"], 200)
        self.assertEqual(r["restart_ms"], 160)
        self.assertGreaterEqual(r["first_miss"], 3)
        y[39] = np.nan
        self.assertIsNone(reopening(y, 39, threshold=0.08))
        t[31:34] = np.nan
        self.assertIsNone(reopening(t, 39, threshold=0.08))

    def test_posture(self):
        eye, lip = (244, 163, 67), (240, 208, 47)
        g = fields(eye, lip)
        for a, b in (("eyes", "offeye"), ("upper", "offupper")):
            np.testing.assert_equal(np.sort(g[a].ravel()), np.sort(g[b].ravel()))
            self.assertTrue(np.all((g[a] >= 0) & (g[a] <= 1)))
        self.assertTrue((g["upper"][:6] == 0).all())
        self.assertEqual((g["eyes"] * g["offeye"]).sum(), 0)
        with self.assertRaises(ValueError):
            fields(lip, eye)

    def test_mask_controls(self):
        t = np.zeros((23, 1920), dtype=np.int16)
        t[:4] = 9000
        for label in EYE:
            self.assertFalse(action(label, "eyes", t, "speaking", 4)[1].any())
        for label in POSTURE:
            self.assertFalse(action(label, "posture", t, "quiet", 4)[1].any())
        a = action("beat", "posture", t, "onset", 4)[1]
        b = action("swapbeat", "posture", t, "onset", 4)[1]
        np.testing.assert_equal(a[:, ::-1], b)
        self.assertGreater(a[0, 0], a[0, 1])
        with self.assertRaises(ValueError):
            action("beat", "eyes", t, "quiet", 4)
        u, v = [action(w, "eyes", t, "quiet", 4)[1] for w in ("eyeearly", "eyelate")]
        np.testing.assert_equal(u + v, np.ones((4, 2)))


class Envelope(unittest.TestCase):
    def test_release(self):
        for steps in (2, 4):
            packet = np.zeros((23, 1920), np.int16)
            packet[:4] = 8192
            self.assertTrue(np.all(mask("hold", "onset", packet, steps)[:, 1]))
            packet[4] = 8192
            self.assertFalse(mask("hold", "onset", packet, steps).any())
            packet[4] = 0
            packet[17] = 8192
            self.assertFalse(mask("spare", "speaking", packet, steps).any())
            self.assertFalse(mask("protect", "onset", packet, steps).any())
            self.assertTrue(np.all(mask("hold", "speaking", packet, steps)[:, 1]))

    def test_partition(self):
        for step in (2, 4):
            for n in range(23):
                p = np.zeros((23, 1920), np.int16)
                p[n] = 2048
                remaining = classify(p)[:16].reshape(2, -1).all(axis=1)
                for label in ["quiet", "onset", "speaking"]:
                    a = mask("high", label, p, step)
                    b = mask("low", label, p, step)
                    self.assertFalse((a * b).any())
                    np.testing.assert_array_equal(a + b, mask("hold", label, p, step))
                    for method in POLICIES:
                        m = mask(method, label, p, step)
                        self.assertFalse(m[:, ~remaining].any())
                        if label == "quiet" or method == "plain":
                            self.assertFalse(m.any())

    def test_packet_shape(self):
        with self.assertRaises(ValueError):
            classify(np.zeros((24, 1920), np.int16))
        with self.assertRaises(ValueError):
            classify(np.zeros((23, 1920), np.float32))


class Timing(unittest.TestCase):
    def test_excerpts(self):
        n = count(1800)
        self.assertEqual(n, 1407)
        x = np.concatenate([32 * i + sample(i, n) + 1 for i in range(n)])
        for t in [5, *CHECKS]:
            check = x[(x > (t - 5) * 25) & (x <= t * 25)]
            np.testing.assert_array_equal(
                check, np.arange((t - 5) * 25 + 1, t * 25 + 1)
            )
        self.assertTrue((np.diff(x) > 0).all())
        with self.assertRaises(ValueError):
            count(1801)

    def test_intervals(self):
        self.assertEqual(seam(15, 17), "mid")
        self.assertEqual(seam(31, 32), "block")
        self.assertEqual(seam(32, 40), "inside")
        self.assertEqual(spans([]), [])
        self.assertEqual(spans([True, True, False, True]), [(0, 2), (3, 4)])
        self.assertEqual(runs(np.array([0.1, 0.1, 0.7, 0.4]), 0.5, 2), 80)
        self.assertIsNone(lock([], 32))
        self.assertAlmostEqual(lock([2, 34, 66], 32), 1.0)

    def test_displacement(self):
        dt = np.ones(768, dtype=int)
        dt[14::24] = 2
        z = np.zeros(
            len(dt),
            dtype=[
                (k, float)
                for k in (
                    "a",
                    "b",
                    "lx",
                    "ly",
                    "rx",
                    "ry",
                    "bx",
                    "by",
                    "speed",
                    "support",
                )
            ],
        )
        z["a"] = np.cumsum(dt) - dt
        z["b"] = np.cumsum(dt)
        z["support"] = 6
        z["bx"] = 2
        z["rx"] = z["lx"] = 3
        z["speed"] = 1
        out = observations(z)
        for key in ("block", "quarter", "half", "rest"):
            self.assertAlmostEqual(out[key + "_jerk"], 0)
            self.assertAlmostEqual(out[key + "_speed"], 1)
        self.assertAlmostEqual(out["net32"], 1)
        self.assertAlmostEqual(out["direct64"], 1)
        z["speed"] = 0
        with self.assertRaises(ValueError):
            observations(z)


if __name__ == "__main__":
    unittest.main()
