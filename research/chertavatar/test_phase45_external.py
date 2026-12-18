"""Public-input arithmetic, without any external network access or new assets."""

import unittest
from importlib.util import find_spec

import numpy as np

from phase45.external import pad, ticks
from phase45.external_read import envelope, lag, scores
from phase45.fixtures import place


class ExternalStudy(unittest.TestCase):
    def test_real_durations(self):
        total, blocks, samples = 0, 0, 0
        for seconds in (15, 30, 60, 120, 300):
            n = 25 * seconds
            sound = np.zeros(n * 1920, dtype=np.int16)
            sound[-1] = 42
            result = pad(sound)
            self.assertEqual(len(result) // 1920, (n + 31) // 32 * 32 + 7)
            self.assertEqual(result[len(sound) - 1], 42)
            self.assertFalse(result[len(sound) :].any())
            sel, face, iqa = ticks({"frames": n, "spans": [(48000, 144000)]})
            self.assertTrue(np.all((sel + 89) % 25 != 24))
            self.assertTrue(np.all(sel < n))
            self.assertEqual(len(iqa), n // 32 * 2)
            self.assertEqual(len(face[(face >= 25) & (face < 75)]), 48)
            total += n * 4
            blocks += 4 * ((n + 31) // 32)
            samples += 4 * len(iqa)
        self.assertEqual(total, 52500)
        self.assertEqual(blocks, 1648)
        self.assertEqual(samples, 3256)

    def test_posture_grid_handles_display_drops_and_partial_blocks(self):
        from phase45.posture import pairs, visible
        from phase45.external_body import frames

        n = 375
        _, selection, _ = ticks(dict(frames=n, spans=[(0, 119000)]))
        light = []
        inp = [(j, np.full((3, 3, 3), j, int)) for j in selection]
        result = list(pairs(frames(n, inp, light)))
        self.assertEqual(
            [d["light"] for d in light],
            [j for j in range(0, n, 4) if visible(j)],
        )
        for t, a, tails in result:
            self.assertTrue((a == t).all())
            for k, arr in tails.items():
                self.assertTrue((arr == t + k).all())
        with self.assertRaisesRegex(ValueError, "Missing public frame"):
            list(frames(n, inp[1:], []))

    @unittest.skipUnless(find_spec("pandas"), "motion table requires pandas")
    def test_common_light_omits_a_whole_interval(self):
        import pandas as pd
        from phase45.public_motion import result

        starts = np.arange(0, 200, 8)
        x = pd.Series(120, index=np.arange(0, 212, 4))
        y = x.copy()
        y[4] = 50
        a = pd.DataFrame(dict(power=4, px=2), index=starts)
        b = pd.DataFrame(dict(power=4, px=3.0), index=starts)
        b.loc[8, "px"] = None
        val = result(x, y, a, b, 110, 8)
        self.assertEqual((val["used"], val["ratio"]), (23, 1.5))
        y[8:18] = 1
        self.assertEqual(result(x, y, a, b, 110, 8)["ratio"], "")
        b.loc[24, "power"] = 3
        with self.assertRaisesRegex(ValueError, "Different audio or grid"):
            result(x, y, a, b, 110, 8)

    @unittest.skipUnless(find_spec("pandas"), "timing report requires pandas")
    def test_deadline_is_per_half(self):
        import pandas as pd
        from phase45.public_rate import summary

        df = pd.DataFrame(
            {
                "key": ["061"] * 4,
                "first": ["split", "fast"] * 2,
                "fast_ms": [1200] * 4,
                "fast_front": [643, 640, 640, 640],
                "fast_back": [557, 560, 560, 560],
                "split_ms": [1800] * 4,
                "split_front": [1000] * 4,
                "split_back": [800] * 4,
            }
        )
        out, per = summary(df, "split", "split", "fast")
        self.assertEqual(out["packets"], 8)
        self.assertEqual((out["late_a"], out["late_b"]), (8, 1))
        self.assertEqual(per[0]["ratio"], 1.5)
        self.assertEqual(out["lo"], "")

    @unittest.skipUnless(find_spec("pandas"), "timing report requires pandas")
    def test_broken_state_clock(self):
        from phase45.public_rate import verify

        sample = dict(
            key="061",
            i=0,
            seed=917289,
            method="native",
            sha="d" * 64,
            saved="a" * 64,
            state=[121 * 1920, 4, *(["c" * 64] * 6), "quiet"],
            ms=940,
            front=939.5,
            back=0.5,
        )
        verify(sample, "061", 0, "native")
        sample["state"][0] -= 1
        with self.assertRaisesRegex(ValueError, "sequence"):
            verify(sample, "061", 0, "native")

    def test_framing_preserves_other_words(self):
        from phase45.external import prompts
        from phase45.framing import ends, scale

        speaking = "In an upper-body video call. Natural speech."
        quiet = "One upper-body video call. Listen."
        self.assertEqual(
            prompts(speaking, quiet, "fixed"),
            (
                "In a fixed-camera video call. Natural speech.",
                "One fixed-camera video call. Listen.",
            ),
        )
        with self.assertRaisesRegex(ValueError, "prompts"):
            prompts(speaking, quiet.lower().replace("upper-body", "side"), "waist")
        a, b = ends(dict(frames=750, spans=[[0, 110000]]))
        self.assertTrue(max(a) < 50 <= 700 <= min(b))
        face = [dict(ok=1, size=14)] * 12
        self.assertEqual(scale(face, face)["span_ratio"], 1)
        self.assertEqual(scale([dict(ok=0)] * 13, face)["span_ratio"], "")

    def test_silent_window_is_matched(self):
        from phase45.quiet_control import compare, shifts

        item = dict(
            key="test",
            frames=1200,
            spans=[[100 * 1920, 160 * 1920], [400 * 1920, 460 * 1920]],
        )
        times = np.array([i for i in range(0, 1200, 4) if (i + 89) % 25 != 24])
        gape = np.zeros(1200)
        active = np.zeros(1200, bool)
        for (a, b, _, _), d in shifts(item):
            self.assertTrue(d and d % 100 == 0)
            active[a:b] = True
            gape[a:b] = 0.32
        events = list(compare(item, times, gape, active))
        self.assertEqual([(e["real"], e["silent"]) for e in events], [(1, 0), (1, 0)])
        active[100 + events[0]["d"]] = True
        with self.assertRaisesRegex(ValueError, "Speech in silent"):
            list(compare(item, times, gape, active))

    def test_schedule(self):
        x = np.full(960, np.int16(9), np.int16)
        a, s = place(100, [(0, x), (80, x)])
        self.assertEqual(s, [[0, 960], [3840, 4800]])
        self.assertEqual(a.sum(), 960 * 18)
        for clips in ([(81, x)], [(0, x), (19, x)], [(25, x), (0, x)]):
            with self.assertRaises(ValueError):
                place(100, clips)

    def test_shift_and_coverage(self):
        n = 375
        x = np.zeros(n * 1920, np.int16)
        x[70 * 1920 : 110 * 1920] = (
            np.random.default_rng(5)
            .integers(50, 30000, (40, 1), dtype=np.int16)
            .repeat(1920)
        )
        _, env = envelope(x)
        curve = lag(np.r_[np.zeros(4), env[:-4]], env, np.ones(n, bool))
        self.assertEqual(max(curve, key=curve.get), 4)
        case = dict(key="x", frames=n, spans=[[70 * 1920, 110 * 1920]])
        _, face, _ = ticks(case)
        observations = [dict(ok=1, left=0.2, right=0.2, gape=env[t] / 8) for t in face]
        z = scores(case, x, face.tolist(), observations)
        self.assertEqual((z["lag_ms"], z["shifted_ms"]), (0, 120))
        self.assertEqual((z["clear"], z["seen"]), (1, 1))
        self.assertAlmostEqual(z["correlation"], 1)
        blind = scores(case, x, face.tolist(), [dict(ok=0)] * len(face))
        self.assertEqual(blind["coverage"], 0)
        self.assertEqual(blind["clips"], 1)
        self.assertIsNone(blind["correlation"])
