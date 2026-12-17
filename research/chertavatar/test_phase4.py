"""Model-free checks for inference controls and the private timing report."""

import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from phase3.regions import Anchor, maps


class Regions(unittest.TestCase):
    def test_above_is_disjoint_and_has_same_energy(self):
        for x, y in ((204, 238), (231, 198), (231, 272), (65, 128), (444, 334)):
            b = maps((x, y, 64))
            m = b["mouthCue"]
            self.assertEqual(m.shape, (12, 16))
            self.assertEqual(m[int(y // 32), int(x // 32)], 1)
            self.assertEqual(m.sum(), 9)
            self.assertEqual(b["aboveCue"].sum(), 9)
            self.assertEqual((b["aboveCue"] * m).sum(), 0)
            self.assertEqual(b["faceRest"].sum(), 25)
            np.testing.assert_array_equal(m + b["outerCue"], 1)
            np.testing.assert_array_equal(2 * b["halfCue"], m + 1)

    def test_invalid_location_does_not_wrap(self):
        for pos in [
            (-1, 200, 50),
            (82, 118, 60),
            (400, 355, 70),
            (495, 234, 40),
            (230, 199, float("nan")),
        ]:
            with self.assertRaises(ValueError):
                maps(pos)

    def test_anchor_has_no_future_information(self):
        seen = []

        def detect(frame):
            seen.append(frame)
            return 201, 225, 57

        a = Anchor()
        self.assertIs(a.after(3, 4, [3, 4], detect, maps), a)
        b = a.after(5, 6, [13, 14], detect, maps)
        self.assertIsNone(a.bank)
        self.assertIsNotNone(b.bank)
        self.assertIs(b.after(7, 8, [44], detect, maps), b)
        self.assertIsNone(b.after(7, 0, [99], detect, maps).bank)
        self.assertIsNone(a.after(5, 6, [77], lambda _: None, maps).bank)
        self.assertEqual(seen, [14])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Needs Torch")
class QueryTests(unittest.TestCase):
    def test_smooth_color_guard_does_not_follow_a_vertical_shift_in_the_window(self):
        import torch

        from phase4.face_color import protect

        ref = torch.tensor([8.0, 23.0])
        p = ref + torch.tensor([[0, -5], [2, 1], [0, 3.2], [4, 5], [1, 7]])
        torch.testing.assert_close(
            protect(p, ref, 10), torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0])
        )
        torch.testing.assert_close(
            protect(p, ref, 10), protect((p + 8) * 2, (ref + 8) * 2, 20)
        )

    def test_constrained_drift_keeps_rank_motion_and_size(self):
        import torch

        from phase4 import phaseangle as p

        generator = torch.Generator().manual_seed(922)
        x = torch.randn((1, p.TOKENS * 4, p.CHANNELS), generator=generator)
        portrait = torch.randn((1, p.TOKENS, p.CHANNELS), generator=generator)
        axis = p.directions(portrait)["coarse"]
        expected = (p.steer(x, axis) - x).norm()
        for name in ("aboveCue", "mouthCue"):
            mask = maps((236, 219, 49))[name].astype(bool)
            matrix = p.avoid(mask)
            self.assertEqual(np.linalg.matrix_rank(matrix), 19)
            for dtype in (torch.float32, torch.bfloat16):
                current = x.to(dtype)
                y = p.steer(current, (axis, torch.tensor(matrix)))
                d = (y.float() - current.float()).reshape(4, *p.SHAPE, -1)
                self.assertEqual(d[:, mask].count_nonzero(), 0)
                if dtype == torch.float32:
                    self.assertAlmostEqual(d.norm().item(), expected.item(), places=4)
                    self.assertLess(d.mean((1, 2)).abs().max(), 1e-6)
                    self.assertLess(d.diff(dim=0).abs().max(), 1e-6)
                    f = torch.fft.fft2(d, dim=(1, 2))
                    self.assertLess(f[:, 4:-3].abs().max(), 1e-5)
                    self.assertLess(f[:, :, 4:-3].abs().max(), 1e-5)
        with self.assertRaises(ValueError):
            p.avoid(np.ones((12, 16)))

    def test_phase_prior_preserves_noise_power_and_temporal_changes(self):
        import torch

        from phase4 import phaseangle as p

        g = torch.Generator().manual_seed(293)
        prior = torch.randn((1, p.TOKENS, p.CHANNELS), generator=g)
        raw = torch.randn((1, 4 * p.TOKENS, p.CHANNELS), generator=g)
        start = raw.clone()

        def grid(a):
            return a.view(4, *p.SHAPE, p.CHANNELS).permute(0, 3, 1, 2)

        x = grid(raw)
        axis = p.directions(prior)
        with self.assertRaises(ValueError):
            p.directions(prior[:, :16])
        with self.assertRaises(ValueError):
            p.steer(raw[:, : p.TOKENS], axis["coarse"])
        base = torch.fft.fftn(x, dim=(0, 2, 3))

        def alignment(z):
            return (axis["coarse"] * z[:1].conj()).real.sum()

        norm = []
        for arm, direction in axis.items():
            result = p.steer(raw, direction)
            y = grid(result)
            self.assertTrue(torch.equal(start, raw))
            self.assertTrue(torch.equal(result, p.steer(raw, direction)))
            self.assertTrue(
                torch.equal(
                    p.steer(raw.bfloat16(), direction),
                    p.steer(raw.bfloat16(), direction),
                )
            )
            torch.testing.assert_close(
                y.diff(dim=0), x.diff(dim=0), atol=2e-6, rtol=1e-6
            )
            f = torch.fft.fftn(y, dim=(0, 2, 3))
            torch.testing.assert_close(f.abs(), base.abs(), atol=3e-5, rtol=2e-6)
            torch.testing.assert_close(
                f[:, :, 0, 0], base[:, :, 0, 0], atol=3e-5, rtol=2e-6
            )
            if arm == "coarse":
                self.assertGreater(alignment(f), alignment(base))
            if arm == "away":
                self.assertLess(alignment(f), alignment(base))
            norm.append((x - y).norm().item())
        self.assertGreater(min(norm), 0.1)
        self.assertLess(max(norm) / min(norm), 1.00001)

    def test_relaxation_depends_on_proximity_not_position(self):
        import torch

        from phase3.interval_cues import RegionCue

        cue = RegionCue("cpu")
        cue.regions = cue.materialize((212, 220, 70))
        ptr = cue.mask.data_ptr()
        for start, expected in (
            (6, (0, 1)),
            (8, (0.5, 0)),
            (15, (1, 0)),
            (16, (1, 0.5)),
            (22, (1, 0.5)),
            (23, (1, 1)),
        ):
            x = np.zeros((23, 1920), np.int16)
            x[start : start + 1] = 3200
            for name, pair in (
                ("easeLead", expected),
                ("easeRest", tuple(1.5 - v if v else 0 for v in expected)),
                ("softMouth", tuple(0.5 if v else 0 for v in expected)),
                ("firmMouth", tuple(0.75 if v else 0 for v in expected)),
            ):
                cue.stage(name, x)
                cue.select("onset")
                gold = torch.tensor(pair).view(1, 2, 1, 1) * cue.regions["mouthCue"]
                self.assertTrue(torch.equal(cue.mask, gold))
                self.assertEqual(ptr, cue.mask.data_ptr())
                cue.stage(name, x)
                cue.select("quiet")
                self.assertEqual(cue.mask.sum().item(), 0)
                cue.select("speaking")
                self.assertEqual(cue.mask.sum().item(), 0)

    def test_spatial_correction_changes_only_the_intended_queries(self):
        import torch

        from phase3.interval_cues import SPATIAL, RegionCue

        cue = RegionCue("cpu")
        ptr = cue.mask.data_ptr()
        cue.regions = cue.materialize((212, 220, 70))
        x = np.zeros((23, 1920), np.int16)
        x[8:16] = 310
        for n in (2, 4, 12):
            cue.stage("mouthCue", x)
            cue.select("onset")
            q = torch.zeros(1, n * SPATIAL, 4)
            same = q.clone()
            blank = torch.zeros(1, 7, 4)

            def read(z, k, v, h, mask):
                return z + k[:, :1]

            hook = cue.wrap(read, blank + 1, blank)
            got = hook(q, blank, blank, 2)
            expected = torch.zeros_like(q)
            left = 8 * SPATIAL if n == 12 else 0
            expected[:, left : left + SPATIAL] = cue.regions["mouthCue"].view(1, -1, 1)
            self.assertTrue(torch.equal(got, expected))
            self.assertTrue(torch.equal(q, same))
            self.assertEqual(cue.mask.data_ptr(), ptr)
            cue.select("speaking")
            self.assertFalse(cue.mask.any())
        cue.stage("halfCue", x)
        cue.select("quiet")
        self.assertFalse(cue.mask.any())

    def test_listener_cannot_leak_to_speech_or_another_branch(self):
        import torch

        from phase3.interval_cues import LAYERS, RegionCue

        cue = RegionCue("cpu", long_pause=True)
        base = [torch.zeros(1, 2, 5) for _ in range(48 * 8)]
        bank = SimpleNamespace(
            source={"quiet": base, "attendMiddle": [x + 1 for x in base]}
        )
        regions = cue.materialize((211, 224, 63))
        with self.assertRaises(ValueError):
            cue.arm("nearRest", regions)
        for layer in LAYERS:
            for j in range(4):
                cue.projected(bank, 8 * layer + j)
        handles = [v.data_ptr() for v in cue.held.values()]
        cue.bind(bank)
        self.assertEqual(handles, [v.data_ptr() for v in cue.held.values()])
        self.assertTrue(
            all(torch.equal(x, torch.ones_like(x)) for x in cue.held.values())
        )
        self.assertFalse(any(bool(x.any()) for x in base))
        cue.arm("nearRest", regions)
        cue.select("quiet")
        self.assertEqual(cue.mask.sum(), 18)
        cue.select("quiet")
        self.assertFalse(cue.mask.any())
        for profile in ("onset", "speaking"):
            cue.arm("outerRest", regions)
            cue.select(profile)
            self.assertFalse(cue.mask.any())
        with self.assertRaises(ValueError):
            cue.bind(bank)


class FeatureSelection(unittest.TestCase):
    @staticmethod
    def inputs():
        from phase4.response import ROUTES, STUDY

        return [
            {
                "key": key,
                "method": module,
                "layer": layer,
                "block": b,
                "mode": "sound" if b > 1 else "silent",
                "fixed": 0.01 * b,
                "one": 0.02 * b,
                "two": 0.005 * b,
                "ref": b * 0.2,
                "recent": b * 0.1,
                "active": b * 0.7,
                "unchanged": float(b == 0),
            }
            for key in STUDY
            for module in ROUTES
            for layer in range(48)
            for b in range(6)
        ]

    def test_selection_uses_the_screen_only(self):
        import pandas as pd

        from phase4 import response as r

        x = self.inputs()
        self.assertEqual(len(r.select(x)), 90)
        self.assertEqual(len(r.select(x, count=1)), 0)
        self.assertEqual(len(r.select(x, count=2)), 90)
        self.assertFalse({0, 24, 47}.intersection(layer for layer, _ in r.select(x)))
        x[-19]["fixed"] = 72
        self.assertEqual(len(r.select(x)), 90)
        records = r.verify(pd.DataFrame(x))
        self.assertEqual(records["max"].max(), 72)
        x[19]["fixed"] = 82
        self.assertEqual(len(r.select(x)), 89)

    def test_missing_data_or_nonrepeat_quiet_raises(self):
        from phase4 import response as r

        x = self.inputs()
        for data in (x[1:], x + x[:1], [dict(x[0], ref=0.01), *x[1:]]):
            with self.assertRaises(ValueError):
                r.select(data)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class MapReuse(unittest.TestCase):
    def test_correction_is_position_specific(self):
        import torch

        from phase4 import reuse

        x = torch.arange(32).reshape(4, 2, 4).float()
        z = torch.ones_like(x)
        z[::2] *= 3
        self.assertTrue(torch.equal(reuse.refresh(x, None, 0), x))
        self.assertTrue(torch.equal(reuse.refresh(x, (x + z)[-2:], 2), x + z))
        self.assertTrue(torch.equal(reuse.refresh(x, (x + z)[-1:], 1), x + 1))
        base = x.unsqueeze(0).repeat(3, 1, 1, 1)
        new = base.clone()
        new[0] += z
        e = reuse.errors(base, new)
        self.assertEqual(e["two"], 0.0)
        self.assertGreater(e["one"], 0.0)
        for n in (1, 3):
            with self.assertRaises(ValueError):
                reuse.refresh(x, x[:3], n)

    def test_reuse_keeps_fresh_rows_and_spatial_displacements(self):
        import torch

        from phase4.protect import substitute

        x = torch.arange(72).reshape(1, 24, 3).float()
        anchor = torch.zeros(4, 2, 3)

        def project(value, **kw):
            return value * 2

        for n in range(3):
            y = substitute(project, anchor, n, x)
            self.assertTrue(torch.equal(y[:, 8 - 2 * n :], 2 * x[:, 8 - 2 * n :]))
            predicted = (
                x[:, 8 - 2 * n : 8].repeat(1, (4 - n) // max(n, 1), 1) * 2
                if n
                else x[:, :8] * 0
            )
            self.assertTrue(torch.equal(y[:, : 8 - 2 * n], predicted))
            entirely = substitute(project, anchor, n, x[:, :3])
            self.assertTrue(torch.equal(entirely, 2 * x[:, :3]))
        with self.assertRaises(ValueError):
            substitute(project, anchor, 1, x, pe=torch.ones(2))
        with self.assertRaises(ValueError):
            substitute(project, anchor, 1, x, mask=torch.zeros(1, 1, 24, 10))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class AttentionTemperature(unittest.TestCase):
    def test_entropy_sign_and_head_control(self):
        import torch

        from phase4.temperature import temperatures, tension

        states = torch.stack((torch.eye(12), torch.ones(12, 12) / 12))
        estimated = tension(states)
        torch.testing.assert_close(
            estimated, torch.tensor([-1.0, 1.0]), atol=2e-5, rtol=0
        )
        x = estimated.expand(48, -1)
        forward = temperatures(x, "energy")
        torch.testing.assert_close(
            forward * temperatures(x, "reverse"), torch.ones_like(x)
        )
        torch.testing.assert_close(temperatures(x, "joint"), torch.ones_like(x))
        torch.testing.assert_close(
            temperatures(x, "flat"), torch.ones_like(x), atol=1e-5, rtol=0
        )
        self.assertTrue(torch.equal(forward[0], torch.ones(2)))
        self.assertLess(forward[-1, 0].item(), 1)
        self.assertGreater(forward[-1, 1].item(), 1)
        with self.assertRaises(ValueError):
            tension(torch.ones(2, 4, 8))

    def test_projection_is_single_use_on_active_queries(self):
        import torch

        from phase4.temperature import Thermostat, temporal

        t = Thermostat()
        q = torch.ones(1, 2304, 6, dtype=torch.bfloat16)
        values = temporal(q, q, 2)
        self.assertEqual(tuple(values.shape), (16, 2, 12, 12))
        torch.testing.assert_close(values, torch.ones_like(values) / 12)
        engine = SimpleNamespace(branches={}, prepare=lambda *args: args[-3:])
        t.stage(torch.ones(48, 2), "energy", "cpu")
        with t.install(engine):
            for i in range(48):
                output, k, v = engine.prepare(None, (0, 4 * i), 1536, q, q, q)
                self.assertTrue(torch.equal(q[:, :1536], output[:, :1536]))
                self.assertIs(k, q)
                self.assertIs(v, q)
            self.assertGreater(output[:, -1, 0].item(), 1)
            for key in ((1, 188), (0, 189), (0, 190), (0, 191)):
                self.assertIs(engine.prepare(None, key, 1536, q, q, q)[0], q)
            ptr = t.gains.data_ptr()
            t.stage(torch.ones(48, 2), "joint", "cpu")
            self.assertEqual(t.gains.data_ptr(), ptr)
            self.assertTrue(
                torch.equal(engine.prepare(None, (0, 188), 1536, q, q, q)[0], q)
            )


class PlaybackEvidence(unittest.TestCase):
    def test_idle_encoding_paired_and_missing_condition(self):
        import itertools

        import pandas as pd

        from phase4.attempts import GRID, grid, verify_grid

        tables = []
        for p, (leads, cost, render, challenges) in GRID.items():
            trial = pd.DataFrame(
                itertools.product(
                    ["joint7", "paced7"], range(32), leads, challenges, render, cost
                ),
                columns=["mode", "phase", "lead", "challenge", "front", "codec_ms"],
            )
            trial["packet_ms"] = p
            trial["suffix"] = trial.front.map(render)
            trial["encodes"] = 10
            for name in (
                "idle_discard",
                "abandoned",
                "late",
                "stalls_ms",
                "wait_ms",
                "exposed_ms",
                "max_sent_ms",
                "evaluations",
            ):
                trial[name] = 0
            trial.loc[(trial.phase == 0) & (trial.lead == 6), "wait_ms"] = 20
            tables.append(grid(trial, p))
            with self.assertRaises(ValueError):
                grid(trial.iloc[1:], p)
        counts = verify_grid(pd.concat(tables)).set_index(["packet_ms", "lead"])
        self.assertEqual(counts.loc[(120, 7), "equal"], 1920)
        self.assertEqual(counts.loc[(200, 6), "later"], 48)
        with self.assertRaises(ValueError):
            verify_grid(tables[1])

    def test_late_repair_is_ineligible(self):
        import pandas as pd

        from phase4.repair import fits

        times = pd.DataFrame({"repair": [168.0, 168.0], "codec": [12.0, 12.0]})
        past = pd.DataFrame(
            {
                "old_motion": [520.0, 539.0, 540.0, 670.0],
                "phase": range(4),
                "cut": range(4),
            }
        )
        result = fits(times, past, 40)
        self.assertEqual(result.exposure.tolist(), [520.0, 539.0, 220.0, 350.0])
        with self.assertRaises(ValueError):
            fits(times, past, -1)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence tests")
class MatchedQuality(unittest.TestCase):
    def test_gain_is_paired_and_checks_each_portrait(self):
        import pandas as pd

        from phase4.efficiency import CASES, PHASES, gains

        raw = []
        for index, key in enumerate(CASES):
            for shift in PHASES:
                for arm, gain in (
                    ("joint", 0),
                    ("energy", 1 if key.endswith("07") else -0.25),
                    ("flat", 0.1),
                ):
                    raw.append(
                        {
                            "key": key,
                            "shift": shift,
                            "method": arm,
                            "job": "energy",
                            "technical": 30 + index + gain,
                            "larger": 40 + 2 * gain,
                        }
                    )
        data = pd.DataFrame(raw).sample(frac=1, random_state=39)
        scores = gains(data, "energy").set_index(["panel", "method"])
        e = scores.loc["technical", "energy"]
        self.assertEqual((e.delta, e.wins, e.call02, e.call07), (0.375, 16, -0.25, 1))
        self.assertTrue(e.beats_peers)
        self.assertAlmostEqual(scores.loc[("larger", "energy"), "delta"], 0.75)
        with self.assertRaises(ValueError):
            gains(data.iloc[:-1], "energy")

    def test_a_silent_opening_rules_out_a_faster_match(self):
        import pandas as pd

        from phase4.efficiency import MEASURES, summary

        values = {k: 1.0 for k in MEASURES}
        values.update(
            stress=False,
            key="test",
            job="ref1",
            observed=20,
            center=0.24,
            lag_ms=-40,
            distance=6.0,
            technical=60.0,
            larger=59.0,
            max9=9.0,
        )
        pair = pd.DataFrame(
            [dict(values, method="joint"), dict(values, method="one", false_open=2)]
        )
        times = pd.DataFrame(
            {
                "job": ["ref1"] * 2,
                "method": ["joint", "one"],
                "p50": [103, 99],
                "p95": [120, 115],
                "late": [0, 0],
            }
        )
        t = summary(pair, times).set_index("method")
        self.assertTrue(t.loc["one", "runtime"])
        self.assertFalse(t.loc["one", "speech"])


class DisplayBreakdown(unittest.TestCase):
    def test_reset_after_a_dropped_frame(self):
        from phase4.light_probe import changes

        keep = np.array([61, 62, 63, 65, 66])
        signal = np.array([5.0, 6.0, 7.0, 12.0, 13.0])
        prev = np.arange(5.0)
        r = changes(signal, keep, np.diff(keep // 64) > 0, prev)
        self.assertEqual(
            (r["seam_count"], r["loudest"], r["seam"], r["inside"]), (1, 1, 4.0, 0.0)
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_scales_are_per_channel(self):
        import torch

        from phase4.precision import reference_pack

        x = torch.tensor([[0.0, 0.0], [-128.0, 108.0], [0.001, -0.003]])
        q, s = reference_pack(x)
        self.assertEqual(tuple(s.shape), (3, 1))
        self.assertTrue((s > 0).all())
        self.assertTrue(
            torch.equal(q.float().abs().amax(1), torch.tensor([0.0, 448.0, 448.0]))
        )
        self.assertLess(
            ((q.float() * s - x).abs() / (x.abs() + 1.0e-8)).max().item(), 0.055
        )
        with self.assertRaises(ValueError):
            reference_pack(torch.ones(8))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_all_four_shapes_count_toward_each_mlp(self):
        import itertools

        import pandas as pd

        from phase4 import matrix_report as m

        data = pd.DataFrame(
            list(itertools.product([512], m.SITES, range(4), m.MODES)), columns=m.PAIR
        )
        data["rows"] = data.step.map({0: 2304, 1: 768, 2: 384, 3: 384})
        data["match"] = data.method.eq("bf16")
        data["peak"] = data["relative"] = (~data["match"]) * 0.05
        t = data[m.PAIR].merge(pd.DataFrame({"repeat": range(12)}), how="cross")
        t["ms"] = np.where(t.method.eq("bf16"), 1.0, 0.85)
        _, v = m.score(data, t, [512])
        self.assertTrue(v[v.method != "bf16"].eligible.all())
        self.assertTrue(v[v.method == "bf16"].time_ms.eq(12.0).all())
        with self.assertRaises(ValueError):
            m.score(data, t.iloc[1:], [512])


@unittest.skipUnless(importlib.util.find_spec("torch"), "tensor checks")
class PortraitAttention(unittest.TestCase):
    def test_band_pass_is_orthogonal_and_independent_between_maps(self):
        import torch

        from phase4.fixed_anchor import basis, project

        b = basis()
        torch.testing.assert_close(b.T @ b, torch.eye(16, dtype=b.dtype))
        x = torch.zeros(1, 384, 3, dtype=b.dtype)
        x[0, 6] = 1
        low = project(x, b)
        self.assertEqual(low[:, 192:].abs().max().item(), 0)
        self.assertLess(low.square().sum(), x.square().sum())
        torch.testing.assert_close(low.sum(1), x.sum(1))
        torch.testing.assert_close(project(low, b), low)
        with self.assertRaises(ValueError):
            project(x[:, 1:], b)

    def test_zero_strength_and_fixed_read_are_safe_after_replay(self):
        import torch

        from phase4.fixed_anchor import LAYERS, FixedAnchor, QuietBank

        bank = QuietBank()
        data = torch.zeros((1, 2304, 8), dtype=torch.bfloat16)
        new = torch.full_like(data, 2)
        for layer in LAYERS:
            bank((0, 4 * layer), data, data, new, 1, data)
        read = FixedAnchor("cpu")
        read.stage(bank)
        key = (0, 4 * LAYERS[0])
        self.assertEqual(read.size, 6 * 2 * 768 * 8 * 2)
        for q in (data, data[:, :384]):
            read.select("joint")
            self.assertTrue(torch.equal(read(key, q, data, data, 1, q), q))
            read.select("fixedLow")
            out = read(key, q, data, data, 1, q)
            self.assertTrue(torch.equal(out[:, :-768], q[:, :-768]))
            self.assertGreater(out[:, -768:].min().item(), 0.11)
            self.assertIs(read((1, key[1]), q, data, data, 1, q), q)
            self.assertTrue(torch.equal(read(key, q, data, new, 1, q), out))
            read.select("liveLow")
            self.assertTrue(torch.equal(read(key, q, data, data, 1, q), q))
            self.assertTrue(torch.equal(read(key, q, data, new, 1, q), out))
            read.select("fixedAll")
            self.assertGreater(
                read(key, q, data, data, 1, q)[:, -768:].min().item(), 0.11
            )
        self.assertFalse(data.any())
        self.assertTrue((new == 2).all())
        read.stage(bank)
        self.assertTrue(torch.equal(read(key, data, data, data, 1, data), data))
        with self.assertRaises(ValueError):
            read.stage(QuietBank())


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
class SerialPromptTests(unittest.TestCase):
    def pair(self, normalized=True):
        import torch
        from torch import nn

        attns = [nn.Module(), nn.Module()]
        layers = []
        for a in attns:
            a.to_k = nn.Linear(2, 2)
            a.to_v = nn.Linear(2, 2)
            a.k_norm = nn.LayerNorm(2)
            source = nn.Sequential(a.to_k, a.k_norm) if normalized else a.to_k
            for src in (source, a.to_v):
                p = nn.Module()
                p.frozen = True
                p.source = src
                layers.append(p)
        block = SimpleNamespace(attn2=attns[0], audio_attn2=attns[1])
        model = SimpleNamespace(training=False, transformer_blocks=[block])
        b = SimpleNamespace(
            modules=SimpleNamespace(transformer=SimpleNamespace(velocity_model=model)),
            sigmas=torch.ones(2),
            prompt_contexts={"speaking": object()},
            prompt_cache=None,
        )
        options = {
            "model": model,
            "freeze_text": True,
            "cue_cache": False,
            "normalized_text": normalized,
            "swap": None,
        }
        owner = SimpleNamespace(
            **options,
            priming=False,
            branches={0: object()},
            schedule=b.sigmas,
            prompts=b.prompt_contexts.copy(),
            slots=None,
            text=SimpleNamespace(projections=layers),
        )
        other = SimpleNamespace(**options, text=None)
        return attns, other, b, owner

    def test_prior_projection_reused_and_restored_if_capture_fails(self):
        import torch

        from phase3.share_text import borrow

        for normalized in [False, True]:
            attns, other, b, owner = self.pair(normalized)
            original = [(a.to_k, a.k_norm, a.to_v) for a in attns]
            with (
                self.assertRaisesRegex(RuntimeError, "late"),
                torch.inference_mode(),
                borrow(other, b, owner),
            ):
                self.assertIs(b.prompt_cache, owner.text)
                self.assertIs(attns[0].to_k, owner.text.projections[0])
                self.assertIs(attns[1].to_v, owner.text.projections[3])
                self.assertEqual(
                    isinstance(attns[1].k_norm, torch.nn.Identity), normalized
                )
                raise RuntimeError("late")
            self.assertIsNone(b.prompt_cache)
            self.assertEqual(original, [(a.to_k, a.k_norm, a.to_v) for a in attns])
            self.assertIs(other.text, owner.text)

    def test_refuse_different_inputs_and_layers(self):
        import torch

        from phase3.share_text import borrow

        for replace in (
            "projection",
            "layer",
            "prompt",
            "schedule",
            "text",
            "training",
        ):
            attns, other, b, owner = self.pair()
            if replace == "projection":
                owner.text.projections[1].frozen = False
            elif replace == "layer":
                attns[-1].to_v = torch.nn.Linear(2, 2)
            elif replace == "prompt":
                b.prompt_contexts["speaking"] = object()
            elif replace == "schedule":
                b.sigmas = b.sigmas.clone()
            elif replace == "text":
                owner.normalized_text = False
            else:
                other.model.training = True
            with (
                self.assertRaises(ValueError),
                torch.inference_mode(),
                borrow(other, b, owner),
            ):
                self.fail("changed capture contract")
            self.assertIsNone(b.prompt_cache)
            self.assertIsNone(other.text)


class TransferTests(unittest.TestCase):
    def test_averaging_changes_the_signed_first_moment(self):
        from phase4.lattice import choose, phase_score

        # A four-phase signal with periodic ramp values on a 5:4 grid.
        x = np.arange(24)
        nominal = np.tile(1.25 * x, (16, 1))
        actual = np.tile((x // 4) * 5 + np.array([0, 1.5, 3, 4])[x % 4], (16, 1))
        self.assertAlmostEqual(phase_score(nominal), 0)
        self.assertAlmostEqual(phase_score(actual), 0.2)
        self.assertAlmostEqual(phase_score(actual.T), 0.2)
        self.assertTrue(choose((0, 0.2), 0.13))
        self.assertFalse(choose((0, 0.2), 0.08))
        self.assertFalse(choose((0, 0), 0.13))
        with self.assertRaises(ValueError):
            phase_score(nominal[:, 1:])

    def test_lattice_preserves_dc_and_removes_off_center_bias(self):
        from phase3.detail import cubic
        from phase3.directional import fit

        y, x = np.indices((80, 100), dtype=float)
        high = 2 * x + 0.45 * y + 10
        low = high.reshape(16, 5, 20, 5).transpose(0, 2, 1, 3)
        # Offset averaging in each dimension, matching Pillow on a ramp.
        p = np.array(
            [[1, 0, 0, 0, 0], [0, 0.5, 0.5, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]
        )
        low = (p @ low @ p.T).transpose(0, 2, 1, 3).reshape(64, 80)
        bank = fit([(low, high)], orient=False, variance=0, asymmetric=True)
        np.testing.assert_allclose(bank[0].sum(-1), 1, atol=1e-11)
        np.testing.assert_allclose(bank[1].sum(-1), 0, atol=1e-11)
        a = bank.reshape(2, 5, 5, 8, 8)
        np.testing.assert_allclose(a, a.transpose(0, 2, 1, 4, 3), atol=1e-11)
        patch = low[2:10, 2:10].reshape(-1)
        target = high[5:10, 5:10].reshape(-1)
        default = cubic() @ patch
        for weight in (0, 0.5, 1):
            v = bank[0] + weight * bank[1]
            self.assertLessEqual(abs(v - cubic()).sum(1).max(), 0.650001)
            self.assertLess(
                abs(v @ patch - target).mean(), abs(default - target).mean()
            )

    def test_color_transport_sign_tails_and_nonlinearity(self):
        from phase4.propagation_design import projection

        field = np.zeros((2, 4, 3))
        field[..., :2, 1] = 1
        field[..., 2:, 1] = -1
        base = np.full((8, *field.shape), 127.0)
        bipolar = field * np.repeat([1.0, -0.5], 4)[:, None, None, None]
        drift = 0.15 * field
        stats = projection(
            base, base + bipolar + drift, base - bipolar + drift, field, False
        )
        for k, v in {
            "early": 1.0,
            "late": -0.5,
            "gain": 0.25,
            "even": 0.15,
            "perpendicular": 0.0,
        }.items():
            self.assertAlmostEqual(stats[k], v)
        with self.assertRaises(ValueError):
            projection(base, base, base, field * 0, True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Needs Torch")
    def test_delayed_audio_shift_keeps_the_graph_buffer_unchanged(self):
        import torch

        from phase4.context_map import CLOCK_GRID, EarlierRows, align

        v = torch.arange(8 * 72 * 16).view(1, 8, 72, 16)
        clone = v.clone()
        for horizon, lag, offset in CLOCK_GRID.values():
            self.assertEqual((horizon + lag, offset), (7, -lag))
            if lag:
                u = align(v, lag)
                self.assertTrue(
                    torch.equal(u[:, :, 39:71], clone[:, :, 39 - lag : 71 - lag])
                )
        for lag in (0, -2, 8, 1.5, True):
            with self.assertRaises(ValueError):
                align(v, lag)
        path = EarlierRows(lambda *_: v)
        adjusted = path(None, None)
        self.assertTrue(torch.equal(adjusted[:, :, 39:71], clone[:, :, 35:67]))
        adjusted.zero_()
        self.assertTrue(torch.equal(v, clone))
        self.assertEqual(path.count, 1)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "Needs pandas")
    def test_uninterrupted_start_includes_a_late_second_packet(self):
        from phase4.frontier import earliest

        incoming = np.repeat([100.0, 1200.0], [23, 9])
        cost = {(16, 0): 200.0, (16, 16): 170.0}
        plan = earliest(incoming, cost, "joint", 0, 0)
        self.assertEqual(plan.earliest, 300)
        self.assertEqual(plan.uninterrupted, 730)
        self.assertEqual(plan.last, 16)
        self.assertEqual(plan.busy, 370)
        with self.assertRaises(ValueError):
            earliest(incoming, cost, "joint", 8, 0)

    def test_sensitivity_rank_is_design_only_matched_and_finite(self):
        from phase4.sensitivity_design import (
            BUDGET,
            FOCUS_LAYERS,
            SCREEN,
            STATS,
            choose,
        )

        entries = [
            {
                "key": k,
                "layer": i,
                "horizon": h,
                **dict.fromkeys(STATS, float(i if k in SCREEN else 90 - i)),
            }
            for k in (*SCREEN, "case-4-call07")
            for h in (0, 1)
            for i in FOCUS_LAYERS
        ]
        expected = tuple(FOCUS_LAYERS[:BUDGET])
        self.assertEqual(choose(entries), expected)
        self.assertEqual(choose(entries, reverse=True), FOCUS_LAYERS[-BUDGET:])
        self.assertEqual(choose([x for x in entries if x["key"] in SCREEN]), expected)
        with self.assertRaises(ValueError):
            choose(entries[1:])
        with self.assertRaises(ValueError):
            choose(entries + entries[:1])
        with self.assertRaises(ValueError):
            choose([dict(entries[0], mouth=float("nan")), *entries[1:]])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ProjectionTest(unittest.TestCase):
    def test_held_out_taps_and_negative_controls(self):
        import torch

        from phase4.edge import ARMS, LIMIT, Fit

        gen = torch.Generator().manual_seed(55)

        def sample():
            x = torch.randn((1, 3, 17, 8, 10), generator=gen)
            out = torch.zeros((1, 2, 17, 8, 10))
            y = (x[:, :2, -8:] - x[:, :2, -9:-1]) * 0.01
            return x, out, y

        fit = Fit()
        for _ in range(3):
            fit.observe("a", *sample())
        for calib, test, n in [(["a"], ["a"], 3), (["b"], ["c"], 3), (["a"], ["b"], 2)]:
            with self.assertRaises(ValueError):
                fit.finish(calib, test, n, dtype=torch.float32)
        correct = fit.finish(["a"], ["b"], 3, dtype=torch.float32)
        x, base, y = sample()
        keep = x.clone()
        rms = {}
        for mode in ARMS:
            value = correct.apply(mode, x, base.clone())
            self.assertTrue(torch.equal(value[:, :, :-8], base[:, :, :-8]))
            self.assertLessEqual(value.abs().max().item(), LIMIT + 1.0e-6)
            rms[mode] = (value[:, :, -8:] - y).square().mean().sqrt().item()
        self.assertTrue(torch.equal(x, keep))
        self.assertLess(rms["spatial"], 0.2 * rms["window"])
        self.assertLess(rms["aligned"], 0.2 * rms["shuffle"])
        self.assertLess(rms["half"], 0.7 * rms["window"])
        with self.assertRaises(ValueError):
            correct.apply("dual", x[:, :, :16], base[:, :, :16])
        with self.assertRaises(ValueError):
            correct.apply("aligned", x[:, :2], base)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class RemappedCache(unittest.TestCase):
    def test_cross_embedding_shift_inside_separate_schedule(self):
        import torch

        from phase3.schedule_cache import Schedule
        from phase4.context_map import CrossSchedule

        def make():
            plain = SimpleNamespace(
                _prepare_timestep=lambda: torch.ones(1),
                _prepare_positional_embeddings=lambda **kw: kw["positions"],
            )
            owner = SimpleNamespace(
                simple_preprocessor=plain,
                cross_pe_max_pos=16,
                audio_cross_attention_dim=128,
                _prepare_cross_attention_timestep=lambda: torch.zeros(1),
            )

            def prepare(modality, other):
                plain._prepare_timestep()
                own = plain._prepare_positional_embeddings(positions=modality.positions)
                av = plain._prepare_positional_embeddings(
                    positions=modality.positions[:, :1],
                    inner_dim=128,
                    max_pos=[16],
                    use_middle_indices_grid=True,
                )
                owner._prepare_cross_attention_timestep()
                return own, av

            owner.prepare = prepare
            return owner

        def make_input():
            return SimpleNamespace(
                latent=torch.ones(1, 2, 3),
                timesteps=torch.zeros(1, 2, 1),
                positions=torch.arange(4).view(1, 1, 2, 2).float(),
                sigma=torch.ones(1),
            )

        video, audio = make(), make()
        v, a = make_input(), make_input()
        model = SimpleNamespace(
            video_args_preprocessor=video, audio_args_preprocessor=audio, training=False
        )
        original = Schedule(model)
        moved = CrossSchedule(model)
        with torch.inference_mode():
            trial = [
                original,
                moved,
                CrossSchedule(model, -7),
                CrossSchedule(model, -3),
            ]
            for plan in [*trial, *reversed(trial)]:
                with plan.install(model):
                    for _ in range(2):
                        video.prepare(v, a)
                        own, cross = audio.prepare(a, v)
                        torch.testing.assert_close(own, a.positions)
                        torch.testing.assert_close(
                            cross, a.positions + getattr(plan, "offset", 0) / 25
                        )
            for plan in trial:
                self.assertEqual(plan.stats()["schedule_hits"], 2)
                self.assertEqual(plan.stats()["schedule_fills"], 2)
                self.assertEqual(plan.stats()["schedule_changes"], 0)
            self.assertTrue(torch.equal(audio.prepare(a, v)[1], a.positions))


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
class TransferSafety(unittest.TestCase):
    def test_active_packet_and_storage(self):
        import torch

        from phase4.download import Readback
        from phase4.transfer import sizes

        def prior(_):
            return None

        b = SimpleNamespace(_readback=prior)
        r = Readback(512, locked=False, partial=True)
        data = torch.from_numpy(np.full(sizes(512), 34, dtype=np.uint8))
        with r.bind(b, 0, 16):
            callback = b._readback
            out = callback(data)
            self.assertFalse(out[16:].any())
            y = out[:16].copy()
            with self.assertRaises(ValueError):
                callback(data)
            with self.assertRaises(ValueError), r.bind(b, 0, 32):
                pass
        self.assertIs(prior, b._readback)
        with self.assertRaises(ValueError):
            callback(data)
        data.numpy().fill(17)
        with r.bind(b, 0, 32):
            np.testing.assert_equal(b._readback(data), data.numpy())
        with r.bind(b, 0, 16):
            self.assertTrue((b._readback(data)[0] == 17).all())
        self.assertTrue((y == 34).all())
        self.assertEqual(r.transferred, 2 * data.numel())
        self.assertEqual(r.count, [2, 0, 1])

    def test_failed_packet_releases_reader(self):
        import torch

        from phase4.download import Readback

        b = SimpleNamespace(_readback=None)
        r = Readback(512, locked=False, partial=False)
        with self.assertRaises(ValueError), r.bind(b, 0, 16):
            b._readback(torch.zeros(1))
        self.assertIsNone(b._readback)
        self.assertTrue(r.free)
        with self.assertRaises(ValueError), r.bind(b, 16, 32):
            pass
        with self.assertRaises(ValueError), r.bind(b, 16, 48):
            pass


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
class MotionAndColor(unittest.TestCase):
    def setUp(self):
        import torch

        from phase3.photometry import TintGuard
        from phase4.alignment import Register

        g = torch.Generator().manual_seed(1234)
        planes = torch.randint(40, 210, (1, 48, 64, 3), dtype=torch.uint8, generator=g)
        self.reg = Register(
            TintGuard(planes.repeat_interleave(8, 1).repeat_interleave(8, 2))
        )

    def test_color_distribution_cannot_identify_a_translation(self):
        import torch

        from phase4.palette import Palette

        a = self.reg.a
        score = Palette(a)
        move = a.roll(2, 3)
        direct, lower, ratio, w = score.assess(move)
        self.assertGreater(float(direct), 2)
        self.assertEqual(float(lower + ratio + w), 0)
        offset = torch.zeros_like(a)
        offset[:, 1] = 15
        _, _, r, weight = score.assess(a + offset)
        self.assertAlmostEqual(float(r), 1, places=6)
        self.assertEqual(float(weight), 1)
        with self.assertRaises(ValueError):
            score.assess(move[:, :, :, :32])

    def test_motion_recovery_preserves_a_real_opponent_change(self):
        import torch

        from phase3.color_axis import target

        a = self.reg.a
        goal = (
            target("green", a.device).repeat_interleave(4, 2).repeat_interleave(4, 3)
            * 2
        )
        x = torch.cat([a, a.roll((2, -5), (2, 3)), a.roll((-3, 2), (2, 3)) + goal], 0)
        check = x.clone()
        observed, dx, dy = self.reg.translation(x)
        self.assertEqual(dx.tolist(), [0, -5, 2])
        self.assertEqual(dy.tolist(), [0, 2, -3])
        torch.testing.assert_close(observed[:2], a.expand(2, -1, -1, -1))
        torch.testing.assert_close(observed[2:], a + goal)
        output, *_ = self.reg.detect(x)
        self.assertEqual(float(output["shift"][1].abs().max()), 0)
        self.assertGreater(float(output["shift"][2].abs().max()), 8)
        self.assertTrue(torch.equal(check, x))
        self.assertTrue(torch.equal(self.reg.a, x[:1]))

    def test_large_and_textureless_shifts_default_to_identity(self):
        import torch

        from phase3.photometry import TintGuard
        from phase4.alignment import Register

        bad = self.reg.a.roll(18, 3)
        corrected, *_ = self.reg.translation(bad)
        self.assertTrue(torch.equal(corrected, bad))
        gray = Register(TintGuard(torch.full((1, 384, 512, 3), 80, dtype=torch.uint8)))
        moved, dx, dy = gray.translation(gray.a)
        self.assertEqual(int(dx.abs() + dy.abs()), 0)
        self.assertTrue(torch.equal(moved, gray.a))


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
class FaceResidual(unittest.TestCase):
    def test_shared_fit_cannot_move_texture_on_a_constant_field(self):
        import torch

        from phase4.face_color import FaceColor
        from phase4.face_policy import GRID

        img = torch.full((1, 384, 512, 3), 85, dtype=torch.uint8)
        layer = FaceColor(img, (256, 160, 96), mode="track")
        f = torch.zeros(1, 3, 48, 64)
        fit = tuple(torch.zeros(1) for _ in range(4))
        for method in GRID:
            offset = layer.local(f, f, fit, method)
            self.assertEqual(float(offset.abs().max()), 0)
        self.assertTrue(torch.equal(img, layer(img)))
        with self.assertRaises(ValueError):
            FaceColor(img, (256, 160, 96), mode="unknown")

    def test_bound_and_zero_luma_each_frame_independently(self):
        import torch

        from phase4.face_color import FaceColor
        from phase4.face_policy import SETTINGS

        img = torch.full((1, 384, 512, 3), 126, dtype=torch.uint8)
        layer = FaceColor(img, (256, 160, 96), mode="track")
        f = layer.tint.anchor.expand(16, -1, -1, -1).clone()
        f[::2, 0] += 110.0
        a = torch.zeros(16)
        fit = (a, a, torch.ones_like(a), a)
        linear = torch.tensor([[0.09, 0.06], [0.0, 0.0]]).repeat(8, 1)
        with self.assertRaisesRegex(ValueError, "Missing scale"):
            layer.local(f, torch.zeros_like(f), fit, "equal3")
        for method, (cap, _, _) in SETTINGS.items():
            value = layer.local(f, torch.zeros_like(f), fit, method, linear)
            self.assertEqual(float(value[1].abs().max()), 0)
            self.assertGreater(float(value[0].abs().max()), 0)
            self.assertLessEqual(float(value.abs().max()), cap + 1e-4)
            self.assertLess(
                float((value * layer.tint.luma_weights).sum(1).abs().max()), 2e-5
            )


class FaceTransfer(unittest.TestCase):
    def test_each_sample_visible(self):
        from phase4.face_score import ticks

        for n in (24, 240):
            trial = [t for i in range(0, 32 * n, 64) for t in ticks(i)]
            self.assertEqual([t // 4 for t in trial], list(range(n * 8)))
            self.assertTrue(all((t + 89) % 25 != 24 for t in trial))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_either_latent_is_protected(self):
        import pandas as pd

        from phase4.face_report import check_runtime

        base = {
            "portrait": "a",
            "i": 0,
            "latent": 2,
            "noise": 4,
            "sound": 1,
            "silence": False,
            "front": 250,
            "back": 240,
        }
        x = pd.DataFrame([{**base, "rank": v} for v in [0, 1]])
        check_runtime(x, 24)
        for name in ["sound", "latent", "noise", "rank"]:
            y = x.copy()
            y.loc[0, name] += 1
            with self.assertRaises(ValueError):
                check_runtime(y, 24)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_must_survive_compression(self):
        import pandas as pd

        from phase4.face_policy import DISPLAY, TRIALS
        from phase4.face_report import audit

        j = "fresh"
        people, n, _ = TRIALS[j]
        speed = []
        display = []
        for key in people:
            for rank, method in enumerate(DISPLAY):
                row = {"job": j, "key": key, "method": method}
                for i in range(n):
                    speed.append(
                        {**row, "i": i, "rank": rank, "front": 310, "back": 280}
                    )
                for panel in ["rgb", "coded"]:
                    display.append(
                        {
                            **row,
                            "panel": panel,
                            "variant": "full",
                            "n": 8 * n,
                            "lost": 0,
                            "bytes": 12000,
                            "speech": 0.2,
                            "voiced": 0.15,
                            "silent": 0.03,
                            "pause": 0.03,
                            "detail": 50,
                            "step95": 0.1,
                            "chroma": 5,
                            "tail": 12 - rank,
                            "y": 3,
                        }
                    )
        sp = pd.DataFrame(speed)
        d = pd.DataFrame(display)
        self.assertTrue(audit(sp, d, [j])[-1].passed.all())
        d.loc[d.panel.eq("rgb") & d.method.eq(DISPLAY[1]), "voiced"] = 0.12
        self.assertFalse(audit(sp, d, [j])[-1].set_index("panel").aligned.rgb)
        d["voiced"] = 0.15
        d.loc[d.panel.eq("coded") & d.method.eq(DISPLAY[1]), "speech"] = 0.18
        ok = audit(sp, d, [j])[-1].set_index("panel").passed
        self.assertTrue(ok.rgb)
        self.assertFalse(ok.coded)
        with self.assertRaises(ValueError):
            audit(sp, d.iloc[1:], [j])
        sp.loc[0, "front"] = 680
        sp.loc[n + 3, "back"] = 700
        sp.loc[n + 5, "front"] = 700
        self.assertFalse(audit(sp, d, [j])[-1].passed.any())


class SnapshotTests(unittest.TestCase):
    @staticmethod
    def fixture():
        import copy
        from types import SimpleNamespace

        from phase4.deferred import Deferred

        def copy_out(slot):
            return copy.deepcopy((slot.cache, slot.out))

        w = Deferred(copy_out)
        slot = SimpleNamespace(
            cache=SimpleNamespace(populated=True, x=np.ones(3)),
            out={(0, 0): (np.ones((2, 6)), np.zeros((4, 2)))},
        )

        def publish():
            c, p = w.new_buffers(SimpleNamespace(populated=True), {})
            if not w.defer(c, p, slot):
                raise AssertionError("must defer")
            return c, p

        return w, slot, publish

    def test_forward_never_copies_dead_prefix(self):
        import gc

        w, _, publish = self.fixture()
        c, p = publish()
        self.assertTrue(c.populated)
        self.assertEqual(len(p), 1)
        self.assertEqual(p.held_tokens, 6)
        for _ in range(2):
            self.assertTrue(w.acquire(c, p))
        del c, p
        gc.collect()
        w.clear()
        self.assertEqual(
            w.counts, {"issued": 1, "consumed": 2, "expired": 1, "write": 0, "read": 0}
        )

    def test_older_branch_and_foreign_restore(self):
        w, slot, publish = self.fixture()
        a, old = publish()
        w.clear()
        slot.cache.x[:] = 2
        slot.out[0, 0][0][:] = 2
        b, new = publish()
        self.assertTrue(w.acquire(b, new))
        with self.assertRaises(ValueError):
            w.acquire(a, new)
        self.assertFalse(w.acquire(a, old))
        w.record(a, old)
        self.assertTrue(w.acquire(a, old))
        slot.out[0, 0][0][:] = 3
        slot.cache.x[:] = 3
        self.assertEqual(w.counts["write"], 2)
        for i, (cache, kv) in enumerate([(a, old), (b, new)], 1):
            self.assertTrue((kv[0, 0][0] == i).all())
            self.assertTrue((cache.x == i).all())
            with self.assertRaises(ValueError):
                kv[0, 0] = None

    def test_external_reads_are_independent_and_failed_copy_can_retry(self):
        for reader in ("cache", "prefix"):
            w, slot, publish = self.fixture()
            cache, prefix = publish()
            original = w.copy

            def failed(_):
                raise MemoryError

            w.copy = failed
            with self.assertRaises(MemoryError):
                w.clear()
            w.copy = original
            self.assertTrue(w.acquire(cache, prefix))
            if reader == "cache":
                cache.x[:] = 5
            else:
                prefix[0, 0][0][:] = 5
            self.assertTrue((slot.cache.x == 1).all())
            self.assertTrue((slot.out[0, 0][0] == 1).all())
            self.assertFalse(w.acquire(cache, prefix))
            w.clear()
            self.assertEqual((w.counts["read"], w.counts["write"]), (1, 0))

    def test_ordinary_branch_and_fallback(self):
        from types import SimpleNamespace

        w, _, _ = self.fixture()
        c, p = w.new_buffers(SimpleNamespace(), {})
        c.populated = True
        p[0, 0] = (np.zeros((1, 4)), np.zeros(4))
        self.assertEqual(p.held_tokens, 4)
        self.assertFalse(w.acquire(c, p))
        w.record(c, p)
        self.assertTrue(w.acquire(c, p))
        w.enabled = False
        ref, kv = SimpleNamespace(), {}
        a, b = w.new_buffers(ref, kv)
        self.assertIs(a, ref)
        self.assertIs(b, kv)


class ReadoutTest(unittest.TestCase):
    def test_paired_flips_and_occlusion(self):
        from phase4.bearing_signals import angles, select
        from phase4.bearing_trial import measure
        from phase4.features import labels

        p = np.zeros((478, 2))
        for a, b, c, d, e, dx in [
            (33, 133, 468, 159, 145, 150),
            (362, 263, 473, 386, 374, 220),
        ]:
            p[a], p[b] = (dx, 138), (dx + 20, 138)
            p[c], p[d], p[e] = (dx + 12, 139), (dx + 10, 135), (dx + 10, 141)
        p[1] = (196, 178)
        p[61], p[291], p[13], p[14] = (166, 200), (222, 200), (195, 195), (195, 205)
        v = measure(p, False)
        q = p.copy()
        q[:, 0] = 512 - q[:, 0]
        for a, b in ((33, 263), (133, 362), (468, 473), (159, 386), (145, 374)):
            q[[a, b]] = q[[b, a]]
        z = measure(q, True)
        for key in v:
            np.testing.assert_allclose(z[key], v[key])
        x = angles(v, v)
        shut = angles({**v, "lid": 0.05}, v)
        self.assertTrue(np.isnan(shut[:2]).all())
        self.assertTrue(np.isfinite(shut[2:]).all())
        y = labels([np.stack([x, x]), np.stack([shut, x])])
        self.assertEqual(y.shape, (1, 6))
        self.assertTrue(np.isnan(y[0, :2]).all())
        warm = [{"straight": v, "mirrored": v}] * 9
        warm[-1] = {"straight": {**v, "eyes": [1, 1]}, "mirrored": v}
        np.testing.assert_allclose(
            select(warm, "median")["straight"]["eyes"], v["eyes"]
        )

    def test_latent_order_and_precision(self):
        from phase4.features import SHAPE, latent, masks

        x = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
        short = (x.view(np.uint32) >> 16).astype(np.uint16)
        np.testing.assert_array_equal(latent(x.tobytes()), x.transpose(1, 0, 2, 3))
        np.testing.assert_array_equal(
            latent(short.tobytes()),
            (short.astype(np.uint32) << 16).view(np.float32).transpose(1, 0, 2, 3),
        )
        with self.assertRaises(ValueError):
            latent(short.tobytes()[:-1])
        m = masks(np.array([[223, 128], [292, 130], [260, 202]]))
        np.testing.assert_allclose(m.sum((1, 2)), 1)
        with self.assertRaises(ValueError):
            masks(np.zeros((2, 2)))

    def test_temporal_direction_and_null(self):
        from phase4.features import fit, score

        g = np.random.default_rng(2841)
        x = g.normal(size=(490, 16))
        y = x[:, [1, 5]] * np.array([0.5, -0.7])
        y[24] = np.nan
        w = fit(x[:320], y[:320])
        self.assertGreater(score(x[320:], y[320:], w)["fraction"], 0.9)
        self.assertLess(score(x[320:], np.roll(y[320:], 13, axis=0), w)["fraction"], 0)
        with self.assertRaises(ValueError):
            fit(x[:8], y[:8])


class TestPairedWorker(unittest.TestCase):
    def test_switch_invalidates_old_bindings_and_releases_lease(self):
        from phase4.stacked import Pipeline

        p = Pipeline.__new__(Pipeline)
        p.packed, p.plain = object(), object()
        p.original = SimpleNamespace(hits=2, restores=1)
        p.workspace = SimpleNamespace(
            clear=lambda: None, counts={"issued": 0}, hits=5, restores=3
        )
        p.engine = SimpleNamespace(workspace=p.workspace, pixels=p.plain)
        p.reader = SimpleNamespace(free=True, transferred=0)
        p.mode, p.records, p.closed, p.serial = None, [], False, 0

        def new(_, session, look):
            self.assertEqual(look, 7)
            return SimpleNamespace(
                factory=lambda: SimpleNamespace(engine=p.engine, readback=None),
                session=session,
                render=lambda *_: session,
            )

        req = SimpleNamespace(session=object())
        old = p.bind(new, "joint7", None, req.session, 7)
        self.assertIsNone(old.bank.factory().readback)
        self.assertIs(old.render(None, req), req.session)
        p.reader.free = False
        with self.assertRaises(RuntimeError):
            p.bind(new, "lean7", None, req.session, 7)
        p.reader.free = True
        opt = p.bind(new, "lean7", None, req.session, 7)
        self.assertIs(opt.bank.factory().readback, p.reader)
        self.assertTrue(p.workspace.enabled)
        self.assertIs(p.engine.pixels, p.packed)
        with self.assertRaises(ValueError):
            old.render(None, req)
        with self.assertRaises(ValueError):
            opt.render(None, SimpleNamespace(session=object()))
        p.reader.transferred = 99
        p.workspace.counts["issued"] = 5
        p.close()
        p.close()
        with self.assertRaises(ValueError):
            opt.render(None, req)
        self.assertIs(p.engine.pixels, p.plain)
        self.assertIs(p.engine.workspace, p.original)
        self.assertEqual((p.original.hits, p.original.restores), (7, 4))
        self.assertEqual(
            p.records,
            [
                {"mode": "joint7", "bytes": 0, "issued": 0},
                {"mode": "lean7", "bytes": 99, "issued": 5},
            ],
        )


class OriginChecks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs CPU PyTorch")
    def test_silent_codes_and_pcm_remain_time_aligned(self):
        import torch

        from phase4.rebase_state import Alternative, splice

        left, right = [torch.arange(n).view(1, 1, n).float() for n in (4, 32)]
        prev = (left, right)
        current = (left + 4, right + 32)
        session = object()
        holder = SimpleNamespace(
            session=session,
            position=57,
            pcm=(),
            state=(57, 3, None, np.zeros(32), None, prev),
        )
        from dataclasses import make_dataclass

        state = make_dataclass(
            "End",
            [
                "session",
                "position",
                "pcm",
                "state",
                "kv",
                "cache",
                "latents",
                "prepared_profile",
                "decoder_draft",
                "decoder_context",
            ],
        )
        last = state(
            session,
            89,
            (),
            (89, 4, None, np.zeros(32), None, current),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        for t in (8, 24):
            edge = SimpleNamespace(
                position=57 + t,
                origin=57 + t,
                fallback=SimpleNamespace(position=65 + t),
            )
            alt = Alternative(holder, last, t, "ctx")
            out = alt.make(edge, 1)
            self.assertEqual(out.decoder_context, "ctx")
            self.assertEqual(out.state[0], edge.position)
            self.assertEqual(out.state[1], 4)
            for i, n in enumerate((4, 32)):
                start = t * n // 32
                torch.testing.assert_close(
                    out.state[5][i].flatten(), torch.arange(start, start + n).float()
                )
                out.state[5][i].zero_()
            edge.origin += 1
            with self.assertRaises(ValueError):
                alt.make(edge, 1)
        self.assertEqual(current[1].flatten()[0], 32.0)
        for k in (0, 16, 32, 9):
            with self.assertRaises(ValueError):
                splice(prev, current, k)
        with self.assertRaises(ValueError):
            splice(prev, (left, right.double()), 8)
        with self.assertRaises(ValueError):
            splice(prev, (left, right[:, :, :16]), 24)

    def test_only_announced_idle_boundary_can_move(self):
        from phase4.waiting import check_origin

        row = {
            "mode": "shiftD",
            "packets": [
                [0, 25, 0],
                [25, 16, 0],
                [41, 16, 0],
                [57, 8, 0],
                [65, 16, 100],
            ],
            "events": [
                {"event": "divide_idle", "tick": 65, "advance": 8, "slack": 0.8}
            ],
        }
        check_origin(row)
        check_origin(
            {**row, "packets": [*row["packets"][:-1], [65, 8, 0], [73, 16, 100]]}
        )
        for change in (
            {"events": []},
            {"mode": "joint7"},
            {"packets": [*row["packets"][:-1], [65, 8, 1]]},
        ):
            with self.assertRaises(ValueError):
                check_origin({**row, **change})

    def test_transition_measures_changed_pairs_separately(self):
        import pandas as pd

        from phase4 import clock_report as m

        base = []
        for name in m.waiting.SOURCES:
            for phase in range(0, 32, 2):
                for mode in m.MODES:
                    shift = mode == "shiftD" and phase == 0
                    base.append(
                        {
                            "case": name,
                            "phase": phase,
                            "mode": mode,
                            "first_tick": 65 if shift else 73,
                        }
                    )
        turns = pd.DataFrame(base)
        observations = turns.rename(columns={"first_tick": "tick"})
        for feature in [*m.SCREENS, *m.PRESERVE, "rest", "peak", "speech", "span"]:
            observations[feature] = 1
        observations["frames"] = 31
        observations.loc[observations.tick.eq(65), "torso"] = 3
        result = m.quality(turns, observations)
        self.assertFalse(result.loc[result.panel.eq("different"), "passed"].all())
        self.assertTrue(result.loc[result.panel.eq("tied"), "passed"].all())
        observations.loc[0, "tick"] += 1
        with self.assertRaises(ValueError):
            m.quality(turns, observations)


class PulseControl(unittest.TestCase):
    def test_action_uses_previous_packet_only_and_decays(self):
        from phase4.feedback import Actuator

        frames = [object()]
        state = Actuator("dwell")

        def commit(state, n, aperture):
            def locate(frame):
                self.assertIs(frame, frames[-1])
                return (180.0, 210.0, 44.0, aperture)

            return state.after(n - 1, n, frames, locate, lambda _: {"nearRest": 2.0})

        self.assertIsNone(commit(state, 5, 0.10).bank)
        self.assertIsNone(commit(state, 6, 0.01).bank)
        armed = commit(state, 6, 0.06)
        self.assertEqual(armed.bank, {"dwell": 2.0})
        self.assertIsNone(state.bank)
        self.assertIsNone(armed.after(6, 0, frames, None, None).bank)
        self.assertIsNone(armed.after(6, 7, frames, lambda _: None, None).bank)
        for n in [7, 8, 9]:
            armed = commit(armed, n, 0.01)
            self.assertEqual(armed.remaining, 9 - n)
        self.assertIsNone(armed.bank)
        self.assertEqual(commit(Actuator("taper"), 6, 0.07).bank["taper"], 1.0)
        with self.assertRaises(ValueError):
            commit(state, 8, float("nan"))
        self.assertIsNone(commit(Actuator("pulse"), 8, 0.049).bank)

    def test_periodic_negative_control_receives_regular_actions(self):
        from phase3.regions import maps
        from phase4.feedback import Actuator

        s = Actuator("period")
        actions = []
        for i in range(1, 81):
            s = s.after(i - 1, i, [None], lambda _: (256.0, 192.0, 34.0, 0.001), maps)
            if s.bank is not None:
                actions.append(i)
        self.assertEqual(actions, list(range(6, 81, 8)))


class WorkerEvidence(unittest.TestCase):
    def test_hashes_require_common_packet_timeline(self):
        from phase4.stacked_report import common

        row = {
            "packets": [[0, 25, 0, 0], [25, 16, 200, 1], [41, 16, 0, 1]],
            "video_digests": ["a", "b", "c"],
        }
        ends = {"packets": row["packets"][:2], "video_digests": ["a", "b"]}
        self.assertTrue(common((row, row))["same_all"])
        shorter = common((row, ends))
        self.assertTrue(shorter["same_plan"])
        self.assertFalse(shorter["complete"])
        self.assertEqual(shorter["prefix"], 2)
        drift = common((row, {**row, "video_digests": ["a", "x", "c"]}))
        self.assertFalse(drift["same_all"])
        self.assertEqual(drift["different"], 1)
        self.assertFalse(
            common((row, {**ends, "packets": [row["packets"][0], [25, 16, 0, 1]]}))[
                "same_plan"
            ]
        )
        with self.assertRaises(ValueError):
            common((row, {**ends, "video_digests": ["a"]}))


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs CPU PyTorch")
class PagedStarts(unittest.TestCase):
    def test_position_aliases(self):
        import torch

        from phase4.paging import pairs

        x, y = torch.zeros(1), torch.ones(1)
        dst = [(1, x), (2, x)]
        self.assertEqual(len(list(pairs(dst, [(1, y), (2, y)]))), 1)
        for wrong in (
            [(1, y), (2, y.clone())],
            [(1, y)],
            [(2, y), (1, y)],
            [(1, y.double()), (2, y)],
        ):
            with self.assertRaises(ValueError):
                list(pairs(dst, wrong))

    def test_page_ownership_and_overwrite(self):
        import torch

        from phase4.paging import Page, Pager

        p = Pager()
        out = torch.zeros(1)
        p.set_targets([out])

        def page(value):
            q = Page.__new__(Page)
            q.owner = p
            q.host = [torch.tensor([value])]
            return q

        a, b = page(2), page(4)
        p.stage(a)
        self.assertEqual(out.item(), 2)
        self.assertTrue(p.acquire(a, a))
        self.assertIsNone(p.staged)
        p.stage(a)
        p.clear()
        out.zero_()
        self.assertTrue(p.acquire(a, a))
        self.assertEqual(out.item(), 2)
        p.stage(a)
        p.acquire(b, b)
        self.assertEqual(out.item(), 4)
        self.assertEqual((p.loads, p.prefetched), (5, 1))
        with self.assertRaises(ValueError):
            p.acquire(a, b)
        with self.assertRaises(ValueError):
            Pager().stage(a)
        with self.assertRaises(ValueError):
            p.set_targets([out.clone()])


class PrefetchTests(unittest.TestCase):
    def test_only_one_available_midpoint_with_enough_runway(self):
        from phase4.overlap_pages import choose

        active = [121, 137, 153, 169, 185]
        self.assertEqual(choose(active, 185, 140, 4), 169)
        self.assertIsNone(choose(active, 153, 140, 4))
        self.assertIsNone(choose(active, 185, 144, 4))
        self.assertIsNone(choose(active, 185, 0, 0))
        self.assertIsNone(choose(active, 185, 0, 21))
        self.assertEqual(choose([25, 41], 57, 10, 20), 41)
        self.assertIsNone(choose([185, 201], 217, 172, 12))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_short_history_copy_is_distinct_and_preserves_aliases(self):
        import torch

        from phase4.paging import eager_copy

        src = torch.arange(10)
        cache = SimpleNamespace(
            block_caches=[SimpleNamespace(pe=(src, src[:4]), data=src, missing=None)],
            populated=True,
        )
        (cloned, prefix), size = eager_copy(
            cache, {(0, 0): (src, src[:4])}, lambda t: t.clone()
        )
        self.assertEqual(size, 14 * src.element_size())
        view = cloned.block_caches[0]
        self.assertIs(view.data, view.pe[0])
        self.assertIs(prefix[0, 0][1], view.pe[1])
        self.assertTrue(cloned.populated)
        src.zero_()
        self.assertEqual(view.data[-1].item(), 9)
        cache.video_bank = {}
        with self.assertRaises(ValueError):
            eager_copy(cache, {}, lambda t: t.clone())


class TestDecisionRules(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_studies_share_decision_rules(self):
        from phase4.efficiency import image_ok

        m = SimpleNamespace(
            delta=0.5, wins=24, call02=0.1, call07=0.9, beats_peers=True
        )
        for study in ("phaseangle", "energy"):
            self.assertTrue(image_ok(study, m))
            m.beats_peers = False
            self.assertFalse(image_ok(study, m))
            m.beats_peers = True
        m.call02 = -0.501
        for study in ("tile512", "precision", "mixed", "phaseangle", "energy"):
            self.assertFalse(image_ok(study, m))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_gain_must_survive_cue_and_resize(self):
        import pandas as pd

        from phase4 import efficiency as e

        values = []
        for i, person in enumerate(("call02", "call07")):
            for k in range(4):
                for m, v in {
                    "joint": 1,
                    "cueLip": 2,
                    "bothLip": 3,
                    "guided": 3,
                }.items():
                    values.append(
                        {
                            "job": "factor",
                            "method": m,
                            "key": f"case-{k}-{person}",
                            "shift": 0,
                            "technical": v,
                            "larger": 1.5 if m == "guided" and i else v,
                        }
                    )
        data = pd.DataFrame(values)
        scored = e.gains(data, "factor")
        trial = scored[scored.panel == "technical"]
        audit = e.scale_gate(data, scored, trial).set_index("method")
        self.assertFalse(audit.loc["guided", "transfer_ok"])
        self.assertFalse(audit.loc["cueLip", "transfer_ok"])
        self.assertTrue(audit.loc["bothLip", "transfer_ok"])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_fresh_silence_can_follow_receipt_but_stale_hit_cannot(self):
        from phase4.warm import matched_prefix

        row = {
            "name": "search",
            "phase": 0,
            "events": [],
            "mode": "joint7",
            "packets": [[0, 25, 0, 0], [25, 16, 0, 2]],
            "video_ready_ms": 2,
            "dispatch_ms": 10,
            "video_digests": ["a", "b"],
        }
        self.assertEqual(matched_prefix(row, {})["checked"], 41)
        with self.assertRaises(ValueError):
            matched_prefix(row, {25: "different"})
        row.update(
            mode="hot7",
            events=[
                {"event": "opening_hit", "start": t, "elapsed": 0.01, "ticks": n}
                for t, n in [(0, 25), (25, 32)]
            ],
        )
        with self.assertRaises(ValueError):
            matched_prefix(row, {})


class TestHeap(unittest.IsolatedAsyncioTestCase):
    def test_restore_runnable_cyclic_gc(self):
        import gc

        from phase4.heap_policy import make_cycle, stationary

        if gc.get_freeze_count() or not gc.isenabled():
            self.skipTest("Interpreter controlled by host")
        with self.assertRaisesRegex(ValueError, "test"), stationary(True) as info:
            self.assertGreater(info["objects"], 0)
            self.assertTrue(info["automatic"])
            ref = make_cycle()
            gc.collect(2)
            self.assertIsNone(ref())
            with self.assertRaises(RuntimeError), stationary(False):
                self.fail("nested freeze")
            raise ValueError("test")
        self.assertEqual(gc.get_freeze_count(), 0)
        self.assertTrue(gc.isenabled())

    async def test_probe_timed_from_first_scheduled_audio_once(self):
        import asyncio
        import time

        from phase4.heap_policy import arm, collision

        self.assertAlmostEqual(arm(2, None), 2.25)
        self.assertAlmostEqual(arm(2, 35), 2.01)

        async def deliver():
            call.first_reply = (0,)

        call = SimpleNamespace(
            deliver=deliver, first_reply=None, origin=time.monotonic()
        )

        async def measure(*args):
            await call.deliver()
            await call.deliver()
            await asyncio.sleep(0.016)
            return {"exact": True}

        output = await collision(call, measure, 24_000, None, None, 35, None)
        self.assertTrue(output["cycle_freed"])
        self.assertTrue(output["exact"])
        self.assertIs(call.deliver, deliver)


class TestSealedPrefix(unittest.TestCase):
    def test_original_and_subview_are_never_writable(self):
        from phase4.sealed import immutable

        for old in (np.zeros((4, 12, 4, 3), np.uint8), np.zeros((3, 4, 4), np.int16)):
            src = old[:, ::2]
            frozen = immutable(src)
            old.fill(7)
            self.assertEqual(frozen.shape, src.shape)
            self.assertEqual(frozen.dtype, src.dtype)
            self.assertEqual(frozen.sum(), 0)
            for view in frozen, frozen[:1], frozen.base:
                with self.assertRaises(ValueError):
                    view.setflags(write=True)
        with self.assertRaises(ValueError):
            immutable(np.zeros((4, 4, 3), np.uint8))

    def test_nested_header_is_detached_and_read_only(self):
        from phase4.sealed import freeze_json

        header = {"keys": [None, False, 3.4, {"ok": 2}]}
        sealed = freeze_json(header)
        header["keys"][-1]["ok"] = 3
        self.assertEqual(sealed["keys"][-1]["ok"], 2)
        with self.assertRaises(TypeError):
            sealed["keys"][-1]["ok"] = 4
        with self.assertRaises(TypeError):
            sealed["keys"][-2] = 4
        with self.assertRaises(TypeError):
            freeze_json({"events": [np.zeros(3)]})


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
class RegionalTiming(unittest.TestCase):
    def test_only_nonreserved_video_cells_move(self):
        import torch

        from phase4.regional_clock import modification, move_video

        old = torch.zeros(1, 1, 2304, 2)
        old[:, :, :, 1] = 0.32
        region = maps((240, 158, 48))
        for mode, name, direction in [
            ("lagBody", "mouthCue", -1),
            ("leadBody", "mouthCue", 1),
            ("lagOther", "aboveCue", -1),
            ("lagAll", None, -1),
        ]:
            change = modification(region, mode, "cpu")
            new = move_video(old, change)
            self.assertTrue(torch.equal(new[:, :, :1536], old[:, :, :1536]))
            self.assertTrue(
                torch.allclose(
                    new[:, :, :, 1] - new[:, :, :, 0],
                    torch.full_like(new[:, :, :, 0], 0.32),
                )
            )
            delta = new[:, :, 1536:, 0].reshape(4, 12, 16)
            target = (
                torch.zeros(12, 16) if name is None else torch.from_numpy(region[name])
            )
            self.assertTrue(torch.allclose(delta, 0.08 * direction * (1 - target)))
            self.assertEqual(old[..., 0].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            move_video(old[:, :, :768], change)


class VisibleSample(unittest.TestCase):
    def test_every_frame_is_in_its_group_and_would_be_sent(self):
        from phase4.trajectory_score import select

        advanced = 0
        for i in range(0, 50, 2):
            for at, k in zip(select(i), (13, 47), strict=True):
                self.assertIn(at, (k, k + 1))
                self.assertNotEqual((89 + i * 32 + at) % 25, 24)
                advanced += at - k
        self.assertEqual(advanced, 2)


class PublicationCadence(unittest.TestCase):
    def test_dense_and_sparse_share_visible_ticks(self):
        from phase4.cadence import displayed, sample
        from phase4.face_score import ticks

        full = [i for s in range(0, 768, 64) for i in displayed(s)]
        self.assertEqual(len(full), 737)
        self.assertEqual(
            [i for s in range(0, 768, 64) for i in ticks(s)], list(sample(0))
        )
        for offset in range(4):
            x = list(sample(offset))
            self.assertEqual([i // 4 for i in x], list(range(192)))
            self.assertTrue(set(x).issubset(full))
        with self.assertRaises(ValueError):
            list(sample(4))


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
class TestPersistentTint(unittest.TestCase):
    def test_countervailing_change_does_not_result_in_a_constant_correction(self):
        import torch

        from phase4.face_color import sustained

        g = torch.full((32, 3, 2, 3), 4.0)
        g[:16:2] *= -1
        separate = sustained(g, 16)
        self.assertTrue(torch.equal(g, sustained(g, 1)))
        self.assertEqual(separate[:16].count_nonzero(), 0)
        self.assertTrue(torch.equal(separate[16:], g[16:]))
        self.assertTrue(torch.equal(sustained(g[:16], 16), separate[:16]))
        g[16:] = 0
        self.assertTrue(torch.equal(sustained(g, 16)[:16], separate[:16]))
        with self.assertRaises(ValueError):
            sustained(g, 32)
        with self.assertRaises(ValueError):
            sustained(g[:9], 16)

    def test_correction_only_where_existing_mask_permits(self):
        import torch

        from phase4.face_color import sustained

        g = torch.full((16, 3, 2, 3), 2.0)
        self.assertTrue(torch.equal(sustained(g, 16), g / 2))
        g[..., 1] = 1
        g[..., 2] = 4
        g[0, ..., 2] = 0
        y = sustained(g, 16)
        self.assertEqual(y[..., 1].count_nonzero(), 0)
        self.assertEqual(y[0, ..., 2].count_nonzero(), 0)
        self.assertTrue(torch.all(y.abs() <= g.abs()))


class TestClosing(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pandas"), "needs pandas")
    def test_first_displayed_pair_and_restart_censoring(self):
        import pandas as pd

        from phase4 import episodes as e
        from phase4.pause_pixels import ARMS, PANELS

        clock = np.delete(np.arange(24), 9)
        # A skipped picture carries no observation. The next two visible
        # openings count, but the earlier single opening doesn't.
        self.assertEqual(e.onset(clock, np.isin(clock, [2, 8, 10]), 9, 0.5), 6)
        self.assertEqual(e.onset(clock, np.ones(len(clock)), 9, 0.5), 0)
        self.assertEqual(e.onset(clock, clock >= 18, 9, 0.5), 16)
        self.assertEqual(e.onset(clock, clock >= 17, 9, 0.5), 15)
        self.assertEqual(e.onset(clock, np.zeros(len(clock)), 9, 0), 16)

        t = pd.MultiIndex.from_product(
            [PANELS, e.CASES, e.OFFSETS, ARMS],
            names=["panel", "key", "shift", "method"],
        ).to_frame(index=False)
        for tag in ("65", "80", "95"):
            t["reference" + tag] = 7
            t["return" + tag] = 7 + t.method.eq(ARMS[-1]).astype(int)
        t.loc[[0, 3], "return80"] = [0, 16]
        r = e.returns(t)
        arm = r[(r.panel == PANELS[0]) & (r.cut == 0.080)].set_index("method")
        self.assertEqual(arm.loc[ARMS[0], "left"], 1)
        self.assertEqual(arm.loc[ARMS[1], "missing"], 1)
        self.assertEqual(arm.loc[ARMS[1], "comparable"], 30)
        self.assertEqual(arm.loc[ARMS[1], "paired_ms"], 40)
        for bad in (
            t.iloc[1:],
            t.assign(return65=16),
            t.assign(return80=6.5),
            t.assign(reference95=t["return80"]),
        ):
            with self.assertRaises(ValueError):
                e.returns(bad)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "needs pandas")
    def test_fixed_speech_mask(self):
        import pandas as pd

        from phase4 import episodes as e

        methods = e.STUDIES["tailgain"]
        labels = pd.MultiIndex.from_product(
            [e.CASES, e.OFFSETS, methods], names=e.INDEX
        ).to_frame(index=False)
        labels["job"] = "tailgain"
        labels["active_n"] = 1
        labels["suppressed"] = labels.method.eq("tailRamp").astype(int)
        labels["threshold"] = e.TH
        y = labels[labels.method.eq("joint")][["key", "shift"]].assign(
            tick=19, truth=0.1, **{m: 0.084 for m in methods}
        )
        y["tailRamp"] = 0.079
        out = e.sensitivity(labels, y)
        self.assertEqual(out.loc[e.TH, "tailRamp"], len(y))
        self.assertEqual(out.loc[e.TH, "joint"], 0)
        self.assertEqual(out.loc[0.085, "joint"], len(y))
        for bad in [
            y.iloc[1:],
            y.assign(truth=e.TH),
            y.assign(tailRamp=0.084),
            pd.concat([y, y]),
        ]:
            with self.assertRaises(ValueError):
                e.sensitivity(labels, bad.reset_index(drop=True))

    def test_reserve_both_sides_of_the_silent_tail(self):
        from phase4.closing import endings

        x = np.zeros((23, 1920), np.int16)
        self.assertEqual(endings(x), (False, False))
        x[5] = 310
        self.assertEqual(endings(x), (True, False))
        for tick in range(6, 15):
            y = x.copy()
            y[tick] = 150
            self.assertFalse(endings(y)[0])
        x[15] = 300
        self.assertEqual(endings(x), (True, False))
        x.fill(0)
        x[13] = 500
        self.assertEqual(endings(x), (False, True))
        x[22] = 500
        self.assertEqual(endings(x), (False, False))
        with self.assertRaises(ValueError):
            endings(x[:22])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_mask_preserves_quiet_and_then_clears(self):
        from collections import Counter

        import torch

        from phase4.closing import cue_type

        x = np.zeros((23, 1920), np.int16)
        x[5] = 900
        obj = cue_type()("cpu")
        obj.treatment = "edgeQuarter"
        obj.applied = Counter()
        obj.regions = obj.materialize((250, 158, 47))
        address = obj.mask.data_ptr()
        obj.prepare(obj.treatment, x)
        obj.select("speaking")
        self.assertEqual(obj.applied[obj.treatment], 1)
        self.assertTrue(torch.equal(obj.mask[:, 0], obj.mask[:, 1] * 0.25))
        self.assertEqual(obj.mask.sum().item(), 11.25)
        obj.prepare(obj.treatment, x)
        obj.select("quiet")
        self.assertFalse(obj.mask.any())
        obj.select("onset")
        self.assertFalse(obj.mask.any())
        self.assertEqual(address, obj.mask.data_ptr())

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "needs pandas")
    def test_run_length_counts_held_frames_and_stops_at_the_cut(self):
        from phase4.episodes import events

        sel = np.array([True, True, False, True, True, True, False, True])
        ticks = np.array([40, 40, 40, 80, 40, 40, 40, 40])
        np.testing.assert_array_equal(events(sel, ticks), [80, 160, 40])
        np.testing.assert_array_equal(events(~sel, ticks), [40, 40])
        self.assertEqual(len(events(sel & False, ticks)), 0)
        with self.assertRaises(ValueError):
            events(sel, ticks + 40)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "needs pandas")
    def test_last_word_and_silence_failures_cannot_cancel(self):
        import pandas as pd

        from phase4.episodes import check_edges

        df = pd.DataFrame(
            [
                {
                    "method": method,
                    "stress": group,
                    "late_word": 0.1,
                    "active_n": 20,
                    "suppressed": misses[int(group)],
                    "long_ms": long,
                }
                for method, misses, long in [
                    ("joint", [2, 3], 1000),
                    ("cueLip", [2, 3], 240),
                    ("edge", [1, 4], 160),
                    ("pass", [2, 2], 160),
                ]
                for group in [False, True]
            ]
        )
        gates = check_edges(df)
        self.assertFalse(gates.loc["edge", "ending"])
        self.assertTrue(gates.loc["edge", "shorter"])
        self.assertFalse(gates.loc["cueLip", "shorter"])
        self.assertTrue(gates.loc["pass"].all())
        df.loc[0, "active_n"] = 12
        with self.assertRaises(ValueError):
            check_edges(df)


class TangentAtCut(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_boundary_slope_does_not_change_alignment_or_rollover(self):
        import torch

        from phase4.tangent import match, slope_curve

        x = torch.arange(18, dtype=torch.float64).reshape(1, 2, 9, 1, 1)
        original = x.clone()
        last = x[:, :, :1].clone()
        before = last - 2
        w = torch.from_numpy(slope_curve()).view(1, 1, -1, 1, 1)
        for strength in (0, 0.5, 1):
            y = x.clone()
            match(last, before, y, w * strength)
            self.assertTrue(torch.equal(y[:, :, :1], last))
            self.assertTrue(torch.equal(y[:, :, 5:], original[:, :, 5:]))
            self.assertTrue(torch.equal(y[:, :, 1:2], last + 1 + strength))
            self.assertTrue(torch.equal(x, original))
        with self.assertRaises(ValueError):
            match(last, before, x[:, :, :5], w)
        with self.assertRaises(ValueError):
            slope_curve(8)

    def test_motion_between_edges_accounts_for_display_intervals(self):
        from phase4.tangent import follow_through

        series = [
            (i, None, [None, None, (2 if i == 13 else 1, 0)])
            for i in range(23)
            if i != 12
        ]
        smooth = follow_through(series)
        self.assertEqual(smooth["speed8"], 1)
        self.assertEqual(smooth["accel8"], 0)
        series[10][2][2] = (1, 3)
        changed = follow_through(series)
        self.assertGreater(changed["speed_next8"], 3)
        self.assertEqual(changed["accel8"], 3)
        self.assertEqual(changed["accel16"], 0)
        with self.assertRaises(ValueError):
            follow_through(series[:-3])

    def test_fixed_boundary_path_handles_noisy_and_linear_input(self):
        from phase4.tangent import penalty, sustained_spans

        d = np.diff(np.eye(9), n=2, axis=0)
        noisy = np.arange(9, dtype=float)
        noisy[3] += 10
        for lam in (0, 0.25, 1):
            kernel = penalty(lam)
            np.testing.assert_allclose(kernel @ np.arange(9), 0, atol=1e-12)
            result = noisy.copy()
            result[2:7] += kernel @ noisy
            np.testing.assert_allclose(
                result[2:7] - noisy[2:7] + lam * d[:, 2:7].T @ (d @ result),
                0,
                atol=1e-12,
            )
        self.assertLess(np.linalg.norm(d @ result), np.linalg.norm(d @ noisy))
        signal = np.full(100 * 2, 3500, dtype=np.int16)
        a, b = sustained_spans(signal, 2)
        self.assertGreaterEqual(a, 48)
        self.assertGreaterEqual(b - a, 16)
        with self.assertRaises(ValueError):
            sustained_spans(signal * 0, 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_path_never_moves_protected_features_or_terminal_velocity(self):
        import torch

        from phase4.tangent import penalty, regularize

        z = torch.randn((1, 3, 9, 3, 4), dtype=torch.double)
        y = z.clone()
        mask = torch.ones((3, 4), dtype=z.dtype)
        mask[:, 1] = 0
        regularize(y[:, :, :1], y[:, :, 1:2], y, torch.from_numpy(penalty(1)), mask)
        self.assertTrue(torch.equal(z[:, :, :1], y[:, :, :1]))
        self.assertTrue(torch.equal(z[:, :, :, :, 1], y[:, :, :, :, 1]))
        self.assertTrue(torch.equal(z[:, :, 6:], y[:, :, 6:]))
        self.assertFalse(torch.equal(z, y))

    def test_spatial_tangent_has_matched_shift_and_no_lip_support(self):
        from phase4.tangent import preserve_lips

        for shape in ((96, 128), (192, 256), (384, 512)):
            h, w = shape
            base = preserve_lips((208, 230, 86), shape)
            upper = preserve_lips((208, 230, 86), shape, up=True)
            self.assertEqual(base[230 * h // 384, 208 * w // 512], 0)
            self.assertEqual(upper[230 * h // 384, 208 * w // 512], 0.5)
            np.testing.assert_allclose(np.roll(base, -h // 4, axis=0), upper)
            self.assertTrue(np.logical_and(base >= 0, base <= 0.5).all())
        with self.assertRaises(ValueError):
            preserve_lips((32, 114, 28), (120, 120))


class WarmCharges(unittest.TestCase):
    def test_scope_and_single_build(self):
        import pandas as pd

        from phase4 import warm

        t = pd.DataFrame(
            [
                {
                    "case": case,
                    "phase": offset,
                    "mode": m,
                    "dispatch_ms": ms,
                    "construction_ms": 80,
                }
                for m, ms in [("joint7", 100), ("hot7", 60)]
                for case in warm.SOURCES
                for offset in range(0, 32, 4)
            ]
        )
        a = warm.work(t).loc["all"]
        self.assertEqual(a.fewer_ms, 24)
        self.assertEqual(a.uses_to_break_even, 2)
        self.assertAlmostEqual(a.one_build_ratio, 2400 / (1440 + 80))
        self.assertAlmostEqual(a.always_rebuild_ratio, 100 / 140)
        with self.assertRaises(ValueError):
            warm.work(t.iloc[1:])
        t.loc[0, "construction_ms"] = 4
        with self.assertRaises(ValueError):
            warm.work(t)


class ReleaseCues(unittest.TestCase):
    def test_release_clock_respects_temporal_side_and_pcm(self):
        from phase4.closing import quiet_tail, release_gain

        for n in range(9):
            pcm = np.zeros((23, 1920), np.int16)
            pcm[: 8 - n] = -32768
            self.assertEqual(quiet_tail(pcm), n)
            pcm[8:] = 32767
            self.assertEqual(quiet_tail(pcm), n)
            for code in range(4):
                gain = release_gain("tailRamp", "onset", code, n)
                self.assertEqual(gain, min(n / 4, 1) if code == 2 else 0)
                self.assertEqual(
                    release_gain("tailRamp", "speaking", code, n), int(bool(code))
                )
        with self.assertRaises(ValueError):
            quiet_tail(pcm[:-1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_release_is_masked_and_expires(self):
        from collections import Counter

        import torch

        from phase4.closing import tail_type

        q = tail_type()("cpu")
        q.applied, q.trace = Counter(), Counter()
        q.regions = q.materialize((200, 228, 45))
        q.select("speaking")
        q.treatment = "tailRamp"
        pcm = np.zeros((23, 1920), np.int16)
        pcm[:6] = 3000
        original = pcm.copy()
        self.assertEqual(q.prepare(q.treatment, pcm), 1)
        q.select("onset")
        self.assertEqual(q.applied[q.treatment], 0.5)
        self.assertTrue(torch.equal(q.mask[:, 1:2], q.regions["mouthCue"] * 0.5))
        self.assertFalse(q.mask[:, :1].any())
        np.testing.assert_array_equal(pcm, original)
        with self.assertRaises(RuntimeError):
            q.select("onset")
        q.prepare(q.treatment, pcm[::-1].copy())
        q.select("onset")
        self.assertFalse(q.mask.any())


class SolverRoutes(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_quiet_read_uses_the_requested_pass_and_expires(self):
        from collections import Counter

        from phase4.solver_cue import split_cue

        c = split_cue()("cpu")
        for label in ("quiet", "speaking", "onset"):
            c.select(label)
            self.assertTrue(all(not slot.any() for slot in c.per_step))
        c.applied = Counter()
        c.regions = c.materialize((250, 220, 65))
        pcm = np.zeros((23, 1920), np.int16)
        pcm[:8] = 2048
        ids = [slot.data_ptr() for slot in c.per_step]
        self.assertEqual(len(set(ids)), 2)
        after = c.regions["mouthCue"]
        above = c.regions["aboveCue"]
        for arm, gains in [
            ("secondLip", (0.0, 1.0)),
            ("firstLip", (1.0, 0.0)),
            ("joint", (0.0, 0.0)),
            ("halfEach", (0.5, 0.5)),
            ("cueLip", (1.0, 1.0)),
            ("secondUp", (0.0, 1.0)),
        ]:
            c.treatment = arm
            self.assertEqual(c.prepare(arm, pcm), 1)
            with self.assertRaises(RuntimeError):
                c.prepare(arm, pcm)
            c.select("speaking")
            for i, gain in enumerate(gains):
                value = c.per_step[i]
                area = above if arm == "secondUp" else after
                self.assertEqual(value[:, 0].sum(), 0)
                self.assertTrue(value[:, 1:].equal(gain * area))
                self.assertEqual(value.data_ptr(), ids[i])
                self.assertEqual(c.applied[(arm, i)], gain)
            c.prepare(arm, pcm)
            c.select("quiet")
            self.assertEqual(sum(v.sum().item() for v in c.per_step), 0)
        previous = c.mask
        with self.assertRaises(RuntimeError), c.install(None, None, 7):
            pass
        self.assertIs(previous, c.mask)
        with self.assertRaises(AttributeError), c.install(None, None, 0):
            pass
        self.assertIs(previous, c.mask)
        self.assertFalse(c.binding)


class QueryDispatch(unittest.TestCase):
    def test_never_skip_an_active_region(self):
        from phase4.route import choose, indices

        for state in ("quiet", "onset", "speaking"):
            for code in range(4):
                for name, packed in (("dispatch", "dense"), ("routed", "gather")):
                    self.assertEqual(
                        choose(name, state, code),
                        packed if state != "quiet" and code else "plain",
                    )
                self.assertEqual(choose("gather", state, code), "gather")
        with self.assertRaises(ValueError):
            choose("routed", "onset", 4)
        q = indices((256, 180, 56))
        self.assertEqual(q.shape, (18,))
        self.assertEqual(len(set(q)), 18)
        np.testing.assert_array_equal(q[9:], q[:9] + 192)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_masked_read_matches_full_and_changes_no_other_query(self):
        import torch

        from phase3.interval_cues import RegionCue
        from phase4.route import compact, indices

        rng = torch.Generator().manual_seed(492)

        def sample(n):
            return torch.randn((1, n, 16), generator=rng)

        def attend(q, k, v, heads, mask):
            return (q @ k.transpose(-1, -2)).softmax(-1) @ v

        key, value, k, v = (sample(29) for _ in range(4))
        full = RegionCue("cpu")
        small = compact()("cpu")
        grouped = compact(per_tick=True)("cpu")
        position = small.rows.data_ptr()
        ptr = small.weight.data_ptr()
        for n, region in (
            (12 * 192, (256, 158, 58)),
            (4 * 192, (188, 159, 53)),
            (2 * 192, (237, 165, 65)),
        ):
            q = sample(n)
            full.regions = full.materialize(region)
            for layer in small, grouped:
                layer.locate(torch.from_numpy(indices(region)))
                layer.regions = full.regions
            for profile, arm, code in (
                ("quiet", "mouthCue", 3),
                ("onset", "mouthCue", 1),
                ("speaking", "mouthCue", 3),
                ("speaking", "softMouth", 2),
            ):
                for layer in full, small, grouped:
                    layer.pending_name = arm
                    layer.pending = code, 1.0
                    layer.select(profile)
                target = full.wrap(attend, k, v)(q, key, value, 2)
                for layer in small, grouped:
                    result = layer.wrap(attend, k, v)(q, key, value, 2)
                    torch.testing.assert_close(result, target, rtol=1e-6, atol=1e-6)
                self.assertEqual(position, small.rows.data_ptr())
                self.assertEqual(ptr, small.weight.data_ptr())
        small.pending_name = "outerCue"
        with self.assertRaises(ValueError):
            small.select("onset")


class RestMotion(unittest.TestCase):
    def test_low_level_pcm_counts_as_nonsilent_despite_floor(self):
        from phase3 import voice_clock as q

        n = 24
        pcm = q.mask(n, q.DIGITAL, padding=7).astype(np.int16)
        pcm += q.mask(n, padding=7).astype(np.int16) * 1024
        x = np.repeat(pcm, 1920)
        markers = q.verify_signal(x, n)
        self.assertEqual(markers["digital"], (183, 417))
        self.assertEqual(markers["energy"], (183, 418))
        self.assertEqual(markers["active"], 245)
        self.assertEqual(q.pause(36), (343, 577))
        self.assertEqual(q.pause(240), (2560, 3841))
        x[280 * 1920] = 1
        with self.assertRaises(ValueError):
            q.verify_signal(x, n)
        with self.assertRaises(ValueError):
            q.verify_signal(x[:-1], n)

    def test_level_and_change_are_distinct_and_a_missing_face_resets(self):
        from phase4.rest import Rest

        x = np.zeros((16, 384, 512, 3), np.uint8)
        x[-4, 0, 0, 0] = 10
        fixed = Rest.after(x, lambda _: (200, 204, 60, 0.12))
        self.assertTrue(fixed.active("level"))
        self.assertFalse(fixed.active("motion"))
        moving = Rest.after(
            x, lambda rgb: (200, 204, 60, 0.11 if rgb[0, 0, 0] else 0.07)
        )
        self.assertTrue(moving.active("motion"))
        self.assertFalse(moving.active("fixed"))
        missing = Rest.after(
            x, lambda rgb: None if rgb[0, 0, 0] else (200, 204, 60, 0.07)
        )
        self.assertFalse(missing.active("motion"))
        self.assertTrue(missing.active("level"))
        for bad in (None, (100, 10, 60, 0.10), (200, 204, 60, np.nan)):
            self.assertEqual(Rest.after(x, lambda _, value=bad: value), Rest())
        with self.assertRaises(ValueError):
            Rest.after(x[1:], lambda _: None)

    def test_sounding_lookahead_blocks_cue_and_consumes_previous_measure(self):
        from phase4.rest import Feedback

        arms = []
        cue = SimpleNamespace(arm=lambda name, _: arms.append(name), materialize=tuple)
        r = SimpleNamespace(
            engine=SimpleNamespace(interval_cue=cue), active_profile="quiet"
        )
        frames = np.zeros((16, 384, 512, 3), np.uint8)
        frames[-4, 0, 0, 0] = 1
        pilot = Feedback(lambda rgb: (200, 204, 60, 0.08 if rgb[0, 0, 0] else 0.13))
        x = np.zeros(23 * 1920, np.int16)

        def advance(method):
            pilot.render(r, lambda *_: frames, method, x, 2, None)

        advance("motion")
        advance("level")
        advance("motion")
        x[-1] = 1
        advance("motion")
        x.fill(0)
        advance("motion")
        advance("level")
        self.assertEqual(arms, [None, None, "nearRest", None, None, "nearRest"])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_smile_has_no_rhythm_while_speech_does(self):
        from phase4.rhythm import band

        t = np.arange(100) / 25
        self.assertAlmostEqual(band(t * 0 + 0.14), 0)
        self.assertAlmostEqual(band(np.cos(2 * np.pi * 4 * t) + 0.3), 2**-0.5, places=5)
        self.assertLess(band(np.sin(2 * np.pi * 9 * t)), 0.01)
        with self.assertRaises(ValueError):
            band(t[:32])
        t[8] = np.nan
        with self.assertRaises(ValueError):
            band(t)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_first_intervention_has_unchanged_control_prefix(self):
        from phase4 import resumption as v
        from phase4.trajectory import roster

        self.assertEqual(roster("restseed")[:2], roster("quiet10")[:2])
        self.assertNotEqual(roster("restseed")[2], roster("quiet10")[2])
        self.assertEqual(v.starts(), (98, 418, 578, 738))
        x = np.full((768, 2), 0.1)
        x[208:224, 1] = 0.03
        x[418:432, 1] = 0.15

        def test(ticks):
            return list(v.measure(x, ticks, v.starts()))

        rows = test([208, 240, 528])
        self.assertEqual([r["count"] for r in rows], [0, 2, 1, 0])
        self.assertEqual([r["from_equal"] for r in rows], [False, True, False, False])
        self.assertAlmostEqual(rows[1]["trial"], 0.15)
        self.assertAlmostEqual(rows[1]["treated"], 0.03)
        self.assertAlmostEqual(rows[1]["untreated"], 0.1)
        for bad in ([], [240], [208, 208], [208, 400], [209], [208, 80]):
            with self.assertRaises(ValueError):
                test(bad)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
    def test_separate_decoder_and_denoiser_by_reciprocal_changes(self):
        import pandas as pd

        from phase4 import resumption as v

        x = pd.MultiIndex.from_product(
            [v.JOBS, v.r.base.PEOPLE, v.starts(), range(14)],
            names=["job", "key", "tick", "sample"],
        ).to_frame(index=False)
        x["fixed"] = 0.1
        x["changed"] = x.tick.gt(98)
        x["generate"] = 0.1 + 0.04 * x.changed
        x["decode"] = 0.1 + 0.01 * x.changed
        x["level"] = 0.1 + 0.05 * x.changed
        ref = (
            x[x["sample"].eq(0)]
            .rename(
                columns={
                    "fixed": "reference",
                    "level": "trial",
                    "changed": "latent_changed",
                }
            )
            .assign(method="level")
        )
        result = v.mediation(x, ref)
        self.assertTrue(result.model.all())
        self.assertTrue(result.wins.eq(30).all())
        self.assertLess(result.interact.max(), 1e-12)
        rev = x.rename(columns={"decode": "generate", "generate": "decode"})
        self.assertTrue(v.mediation(rev, ref).decoder.all())
        with self.assertRaises(ValueError):
            v.mediation(x.iloc[1:], ref)
        x.at[0, "level"] = 0.4
        with self.assertRaises(ValueError):
            v.mediation(x, ref)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_decoder_prefix_exchange_never_changes_new_codes(self):
        import torch

        from phase4.passage import exchange

        a = torch.arange(32).reshape(1, 2, 8, 2)
        first = a[:, :, :4]
        baseline = a.clone()
        alt = first + 100
        trial = exchange(a, first, alt)
        self.assertTrue(torch.equal(a, baseline))
        self.assertTrue(torch.equal(trial[:, :, :4], alt))
        self.assertTrue(torch.equal(trial[:, :, 4:], a[:, :, 4:]))
        with self.assertRaises(ValueError):
            exchange(a, alt, first)
        with self.assertRaises(ValueError):
            exchange(first, first, alt)


class OnsetProtection(unittest.TestCase):
    def test_start_preserves_onset_and_has_no_effect_when_already_quiet(self):
        from phase4.closing import GUARDS, permit

        for m in GUARDS:
            for p in ["quiet", "speaking", "onset"]:
                self.assertFalse(permit(m, p, 0))
            for code in (1, 2, 3):
                self.assertFalse(permit(m, "quiet", code))
                self.assertEqual(permit(m, "onset", code), m == "cueLip")
                self.assertEqual(
                    permit(m, "speaking", code),
                    m != "joint" and (m != "wholeRest" or code == 3),
                )
        with self.assertRaises(ValueError):
            permit("other", "speaking", 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_guard_slots_reset_between_profiles(self):
        from collections import Counter

        from phase4.closing import cue_type

        bank = cue_type(True)("cpu")
        for profile in ("speaking", "onset", "quiet"):
            bank.select(profile)
            self.assertFalse(bank.mask.any())
        self.assertTrue(callable(bank.arm))
        bank.regions = bank.materialize((262, 208, 40))
        bank.applied = Counter()
        silent = np.zeros((23, 1920), np.int16)
        half = silent.copy()
        half[10] = 4000

        def ask(name, profile, pcm):
            bank.treatment = name
            bank.prepare(name, pcm)
            bank.select(profile)
            return int(bank.mask.sum())

        self.assertEqual(ask("cueLip", "onset", silent), 18)
        self.assertEqual(ask("holdStart", "onset", silent), 0)
        self.assertEqual(ask("holdStart", "speaking", half), 9)
        self.assertEqual(ask("wholeRest", "speaking", half), 0)
        self.assertEqual(ask("wholeRest", "speaking", silent), 18)
        self.assertEqual(ask("holdAbove", "speaking", silent), 18)
        self.assertEqual(ask("holdStart", "quiet", silent), 0)
        self.assertEqual(ask("joint", "speaking", silent), 0)
        self.assertEqual(
            bank.applied, Counter(cueLip=2, holdStart=1, wholeRest=2, holdAbove=2)
        )


class HostPages(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_staging_subsets_with_nonzero_offsets_and_mixed_precision(self):
        import torch

        from phase4.bounce import issue, segments
        from phase4.slabs import Slabs

        values = [
            torch.arange(24, dtype=torch.float32).reshape(4, 6).T,
            torch.arange(8, dtype=torch.bfloat16),
            torch.arange(24, dtype=torch.int64).reshape(4, 6),
        ]
        pool = Slabs(2, 512, pin=False)
        unused = pool(values[1])
        unused.fill_(81)
        src = [pool(x).copy_(x) for x in values]
        dst = [torch.zeros_like(x) for x in values]
        groups = list(segments(zip(dst, src, strict=True), 512))
        self.assertEqual(len(groups), 2)
        shared = torch.empty(512, dtype=torch.uint8)
        for offset, value, group in groups:
            active = shared[: value.numel()].copy_(value)
            issue(offset, active, group)
        for a, b in zip(dst, values, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(unused.eq(81).all())
        with self.assertRaises(ValueError):
            list(segments([(dst[0], src[0])] * 2, 512))
        with self.assertRaises(ValueError):
            list(segments([(dst[0], src[1])], 512))
        with self.assertRaises(ValueError):
            list(segments([(dst[0], src[0])], 256))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_slabs_hold_distinct_formats_and_fail_closed(self):
        import torch

        from phase4.slabs import Slabs

        x = torch.arange(32, dtype=torch.int16).reshape(8, 4)
        inputs = [x, x.t().float(), x[::2, :], x[:1, :].to(torch.bfloat16)]
        pool = Slabs(2, 512, pin=False)
        items = []
        for source in inputs:
            buf = pool(source)
            self.assertEqual(buf.stride(), torch.empty_like(source).stride())
            self.assertEqual(buf.dtype, source.dtype)
            items.append(buf.copy_(source))
        self.assertEqual(pool.occupied, [512, 512])
        self.assertEqual(pool.payload, sum(t.nbytes for t in inputs))
        self.assertEqual(len({v.data_ptr() for v in items}), 4)
        for source, saved in zip(inputs, items, strict=True):
            self.assertTrue(torch.equal(saved, source))
        with self.assertRaises(MemoryError):
            pool(x)
        with self.assertRaises(MemoryError):
            Slabs(1, 256, pin=False)(torch.ones(260))
        with self.assertRaises(ValueError):
            Slabs(1, 380, pin=False)
        del pool
        self.assertTrue(torch.equal(items[1], inputs[1]))


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence tests")
class OpeningCosts(unittest.TestCase):
    def measures(self):
        import pandas as pd

        ticks = [*range(25, 153, 16), *([153] * 4), *([169] * 3), *([185] * 17)] * 8
        return pd.DataFrame(
            [
                {
                    "key": name,
                    "method": mode,
                    "repeat": i,
                    "position": (i + j) % 2,
                    "setup": 2000.0,
                    "wire": 100 * t,
                    "calls": 1 + (t - 25 + 31) // 32,
                    "tick": t,
                    "peak": 64 * 2**30,
                    "audit": 10.0,
                    "exact": True,
                    "wall": [1000.0, 2.0][j],
                    "render": 1.0,
                    "encode": 0.5,
                }
                for name in ("call02", "call07")
                for i, t in enumerate(ticks)
                for j, mode in enumerate(("direct", "sealed"))
            ]
        )

    def test_charge_construction_once_and_reset_on_new_reference(self):
        from phase4.lookup_report import costs

        stats = costs(self.measures())
        self.assertEqual(len(stats), 22)
        end = stats[stats.uses.eq(256)]
        np.testing.assert_allclose(end.ratio, 256000 / 2512)
        np.testing.assert_allclose(end.with_audit, 256 * 1010 / (2000 + 256 * 12))
        np.testing.assert_allclose(stats.every_call, 1000 / 2002)
        self.assertTrue(stats.loc[stats.uses.eq(1), "ratio"].lt(1).all())

    def test_missing_or_modified_pair_is_not_a_measurement(self):
        from phase4.lookup_report import costs

        checks = self.measures()
        for k, value in [
            ("wire", 0),
            ("exact", False),
            ("setup", 1.0),
            ("position", 1),
            ("tick", 41),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                broken = checks.copy()
                broken.loc[0, k] = value
                costs(broken)
        with self.assertRaises(ValueError):
            costs(checks.iloc[1:])


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence tests")
class CoverageChecks(unittest.TestCase):
    def test_mark_missing_shoulders_in_all_arms_without_dropping_faces(self):
        import pandas as pd

        from phase4.repair import ID, paired_shoulders

        t = pd.DataFrame(
            [
                {
                    "key": "test",
                    "index": i,
                    "phase": 0,
                    "method": m,
                    "torso8": -1.0 if m == "b" and i == 0 else 0.0,
                    "torso16": 1.0,
                    "head8": i + 1.0,
                }
                for i in range(2)
                for m in ("a", "b")
            ]
        ).set_index(ID)
        x, n = paired_shoulders(t)
        self.assertEqual(n, 1)
        self.assertTrue(x.head8.equals(t.head8))
        self.assertTrue(x.torso16.isna().tolist() == [True, True, False, False])
        self.assertEqual(x.torso8.sum(), 0.0)
        with self.assertRaises(ValueError):
            paired_shoulders(t.assign(torso16=-1.0))
        with self.assertRaises(ValueError):
            paired_shoulders(t.assign(torso16=-0.5))


class SpatialStabilizer(unittest.TestCase):
    def test_profile_selects_the_repair_without_using_the_future(self):
        from phase4.rigid import offsets, position_solver
        from phase4.tangent import strategy

        self.assertEqual(strategy("phasePose", "onset"), ("lipPath", 1))
        self.assertEqual(strategy("phasePose", "speaking"), ("smallSlope", 2))
        for profile in ("onset", "speaking"):
            self.assertEqual(strategy("uniformPose", profile), ("smallSlope", 1))
        with self.assertRaises(ValueError):
            strategy("phasePose", "listening")
        with self.assertRaises(ValueError):
            strategy("invalid", "onset")
        kernel = position_solver()
        motion = np.zeros((8, 2))
        motion[1, 0] = 1.9
        np.testing.assert_array_equal(
            offsets(motion, kernel, floor=2), np.zeros((5, 2))
        )
        self.assertGreater(np.abs(offsets(motion, kernel, floor=1)).max(), 0)
        motion[1, 0] = 2.5
        np.testing.assert_allclose(
            offsets(motion, kernel, floor=2), 0.5 * offsets(motion, kernel, floor=1)
        )
        with self.assertRaises(ValueError):
            offsets(motion, kernel, floor=0)

    def test_penalty_ignores_uniform_motion_and_limits_large_corrections(self):
        from phase4.rigid import CAP, offsets, position_solver
        from phase4.tangent import penalty

        np.testing.assert_allclose(position_solver(1, 0), penalty(1))
        for velocity in (0, 4):
            kernel = position_solver(velocity=velocity)
            x = np.tile([3.0, -2.0], (8, 1))
            np.testing.assert_allclose(offsets(x, kernel), 0, atol=1.0e-6)
            x[3, :] = [10, -19]
            self.assertAlmostEqual(
                float(np.linalg.norm(offsets(x, kernel), axis=1).max()), CAP, places=5
            )
            np.testing.assert_array_equal(offsets(x * 0.01, kernel), np.zeros((5, 2)))
        with self.assertRaises(ValueError):
            offsets(x[:6], kernel)
        with self.assertRaises(ValueError):
            position_solver(-1)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV required")
    def test_frozen_backdrop_and_committed_pixels(self):
        from phase4.rigid import FacePath

        rng = np.random.default_rng(15)
        head = FacePath([254, 191, 90])
        source = rng.integers(0, 255, (384, 512, 3), dtype=np.uint8)
        seq = np.stack(
            [np.roll(source, k, axis=1) for k in (0, 0, 3, 5, 5, 5, 5, 6, 6, 6)]
        )
        stored = seq.copy()
        from concurrent.futures import ThreadPoolExecutor

        y, peak, ok = head.apply(seq[:2], seq[2:])
        with ThreadPoolExecutor(max_workers=5) as pool:
            concurrent, shift, valid = head.apply(seq[:2], seq[2:], pool=pool)
            np.testing.assert_array_equal(y, concurrent)
            self.assertEqual((peak, ok), (shift, valid))
        self.assertTrue(ok)
        self.assertGreater(peak, 0.25)
        np.testing.assert_array_equal(seq, stored)
        np.testing.assert_array_equal(y[5:], seq[7:])
        np.testing.assert_array_equal(y[:, :, 0], seq[2:, :, 0])
        self.assertFalse(np.array_equal(y, seq[2:]))
        blank = np.zeros_like(seq)
        y, peak, ok = head.apply(blank[:2], blank[2:])
        self.assertFalse(ok)
        self.assertEqual(peak, 0)
        np.testing.assert_array_equal(y, blank[2:])


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence tests")
class RecoveryClock(unittest.TestCase):
    def test_recovery_can_precede_cancellation_but_not_render_completion(self):
        import pandas as pd

        from phase4.clock_report import ARMED, recovery_delays

        rows = [
            {
                "method": arm,
                "phase": i,
                "tick": 193,
                "requested": -200 if arm == "reserveD" else 0,
                "compute": 184,
                "codec": 33,
                "encoded": 200 if arm == "reserveD" else 217,
                "entered": 218,
                "received": 220,
            }
            for arm in ARMED
            for i in (16, 0, 24, 8, 20, 26, 30, 14)
        ]
        t = pd.DataFrame(rows)
        cuts = t[["method", "phase"]].copy()
        cuts["old_motion"] = 270
        cuts["prepared"] = cuts["used"] = t.method.eq("reserveD").astype(int)
        table = recovery_delays(t, cuts)
        self.assertEqual(table.ready.min(), -16)
        self.assertEqual(table.slack.max(), 50)
        with self.assertRaises(ValueError):
            recovery_delays(t.assign(encoded=110), cuts)
        with self.assertRaises(ValueError):
            recovery_delays(t.iloc[1:], cuts)
        with self.assertRaises(ValueError):
            recovery_delays(t, cuts.assign(prepared=1))


class NoiseCoupling(unittest.TestCase):
    def test_recover_every_coefficient_and_reject_decimation(self):
        from phase4.cosine import extend, lift

        rng = np.random.default_rng(55)
        for height, width in ((15, 20), (18, 24)):
            low = rng.standard_normal((5, 12, 16))
            high = rng.standard_normal((5, height, width))
            y, r = extend(low, high)
            flipped, f = extend(low, high, rotated=True)
            np.testing.assert_array_equal(r, f)
            h, w = lift(12, height), lift(16, width)
            np.testing.assert_allclose(h.T @ y @ w, low, atol=1e-11)
            np.testing.assert_allclose(
                h.T @ flipped @ w, low[:, ::-1, ::-1], atol=1e-11
            )
            np.testing.assert_allclose(
                (y**2).sum(), (low**2).sum() + (r**2).sum(), atol=1e-8
            )
            a = np.kron(h, w)
            # Covariance with independent Gaussian z and delta is
            # AA' + (I-AA')(I-AA')', including the boundary cells.
            p = a @ a.T
            q = np.eye(height * width) - p
            np.testing.assert_allclose(p + q @ q.T, np.eye(len(p)), atol=1.0e-12)
        with self.assertRaises(ValueError):
            lift(24, 16)
        with self.assertRaises(ValueError):
            extend(low, high[:3])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_source_mask_bfloat_and_untouched_first_code(self):
        import torch

        from phase4.cosine import error, expand

        rng = np.random.default_rng(553)
        x = rng.standard_normal((1, 4, 12, 16, 128)).astype(np.float32)
        with self.assertRaises(ValueError):
            expand(x, 5, 768)
        x[0, 0] = 0
        for width in (640, 768):
            for rev in (True, False):
                hi, h = expand(x, 5, width, rotated=rev)
                real = torch.from_numpy(hi).bfloat16().float().numpy()
                self.assertFalse(real[0, 0].any())
                self.assertLess(max(error(real, x, h, rotated=rev)), 0.004)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
class ArrivalLimits(unittest.TestCase):
    def test_work_elimination_does_not_eliminate_input_delay(self):
        import pandas as pd

        from phase4 import frontier as f

        trace = pd.DataFrame(
            [
                (name, i, 1_000 + 40 * i, 8)
                for name, n in f.N.items()
                for i in range(1, n + 1)
            ],
            columns=["case", "tick", "ms", "matches"],
        )
        costs = pd.DataFrame(
            [
                (n, b, i, 240)
                for n, count in ((32, 158), (16, 158), (8, 44))
                for b in range(count)
                for i in range(0, 32, n)
            ],
            columns=["ticks", "block", "offset", "ms"],
        )
        turns = pd.DataFrame(
            [
                (case, p, "joint7", f.LEAD[case], True, 0, 3100)
                for case in f.N
                for p in range(0, 32, 4)
            ],
            columns=["case", "phase", "mode", "leading", "exact", "gaps", "delay"],
        )
        turns["answer_low"] = np.where(turns["case"].eq("search"), np.nan, 3300)
        turns["answer_high"] = turns.answer_low + 60
        turns["leading"] = turns.leading.astype(float)
        turns.at[0, "leading"] += 4e-8
        turns.at[0, "answer_low"] += 5e-13
        d = f.acceleration(trace, costs, turns)
        self.assertEqual(len(d), 60)
        self.assertTrue(d.n_content.eq(16).all())
        self.assertTrue(d.continuous.gt(1000).all())
        self.assertTrue(d.saved.ge(0).all())
        np.testing.assert_allclose(d.content_hi - d.content_lo, 60)
        with self.assertRaises(ValueError):
            f.solve(trace, costs, cost_fraction=-1)
        turns.at[0, "answer_low"] += 1
        with self.assertRaises(ValueError):
            f.acceleration(trace, costs, turns)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
class MotionComparison(unittest.TestCase):
    def test_aligned_vectors_account_for_missing_and_skipped_frames(self):
        from phase4.coupling_report import errors

        def sequence(amplitude):
            result = []
            for tick in (10, 11, 13, 14):
                travel = 2 if tick == 13 else 1
                d = amplitude * travel
                # All landmarks travel with the background. Only the residual
                # motion relative to this shared translation should remain.
                region = [[1 + d, 1], [1 + 3 * d, 1], [1, 1 + d], [1, 1]]
                result.append([tick, 0, None, region])
            return {"motion": result}

        records = {
            "base": sequence(0),
            "matched": sequence(1),
            "layout": sequence(2),
            "rotated": sequence(-4),
        }
        records["rotated"]["motion"][1][-1][1] = None
        data = {e["method"]: e for e in errors(records)}
        self.assertEqual(data["matched"]["total"], 3)
        self.assertEqual(data["layout"]["used"], 2)
        self.assertEqual(data["rotated"]["head_rmse"], 4)
        self.assertEqual(data["matched"]["shoulder_rmse"], 2)
        records["matched"]["motion"].pop()
        with self.assertRaises(ValueError):
            errors(records)

    def test_reject_missing_comparisons_and_portrait_regression(self):
        import itertools

        import pandas as pd

        from phase4 import coupling_report as m

        def table(**options):
            return pd.DataFrame(
                list(itertools.product(*options.values())), columns=list(options)
            )

        native = table(width=m.WIDTHS, key=m.grid.CASES, shift=m.cosine.SHIFTS)
        native = native.assign(
            offset=native["shift"],
            seed=5,
            score512=3,
            score640=4,
            head=1,
            shoulder=1,
            excursion=1,
            lag=0,
            speech=0,
            movement=0.25,
            missing=0,
            shape_missing=0,
            quiet_n=20,
            word_mae=0,
            stress=~native.key.str.startswith("case-1-"),
            **dict.fromkeys(m.grid.EVENTS, 0),
        )
        data = native.merge(table(method=m.PAIR), how="cross")
        cost = table(width=m.WIDTHS, method=m.PAIR)
        cost = cost.assign(
            blocks=80, late=0, max_ms=430, job="lift" + cost.width.astype(str)
        )
        noise = table(key=m.grid.CASES, width=m.WIDTHS, method=m.PAIR[1:]).assign(
            low=0.002, high=0.001
        )
        data["head_rmse"] = np.where(data.method.eq("matched"), 0.75, 1)
        data["shoulder_rmse"] = data.head_rmse
        data = data.assign(total=63, used=61)
        good = m.audit(data, cost, noise, native)
        self.assertTrue(good["passes"].all())
        self.assertTrue(good.seed_wins.eq(8).all())
        data.loc[
            data.method.eq("matched") & data.key.str.endswith("call07"), "head_rmse"
        ] = 1.10
        test = m.audit(data, cost, noise, native)
        self.assertFalse(test[test.region.eq("head")]["passes"].any())
        self.assertTrue(test[test.region.eq("shoulder")]["passes"].all())
        with self.assertRaises(ValueError):
            m.audit(data.iloc[1:], cost, noise, native)
        with self.assertRaises(ValueError):
            m.audit(data, cost, noise.assign(low=0.1), native)
        with self.assertRaises(ValueError):
            m.audit(data, cost, noise, native.assign(offset=5))


class Intratick(unittest.TestCase):
    def test_no_future_feature_and_no_inter_clip_difference(self):
        from phase4.intratick import changes

        x = np.arange(7 * 128).reshape(7, 128).astype(float) ** 2
        y = np.arange(14).reshape(7, 2).astype(float) ** 2
        a, b = changes(x, y)
        np.testing.assert_array_equal(a[:, :128], np.diff(x, axis=0)[1:])
        np.testing.assert_array_equal(a[:, 128:], np.diff(x, axis=0)[:-1])
        np.testing.assert_array_equal(b, np.diff(y.ravel())[3:].reshape(5, 2))
        x[4:] *= -1
        y[4:] *= -1
        c, d = changes(x, y)
        np.testing.assert_array_equal(a[:2], c[:2])
        np.testing.assert_array_equal(b[:2], d[:2])
        with self.assertRaises(ValueError):
            changes(x[:2], y[:2])

    def test_mixed_fit_source_count_and_time_control(self):
        from phase4.intratick import ROTATE, rotated

        rng = np.random.default_rng(50)

        def pair(n):
            return rng.normal(size=(n, 256)), rng.normal(size=(n, 2))

        train = [pair(26) for _ in range(3)]
        early = pair(478)
        held, _ = pair(26)
        d = rotated(early, train, held)
        self.assertEqual(set(d), set(ROTATE))
        np.testing.assert_allclose(d["time"], np.mean([t[1] for t in train], axis=0))
        early[1][48:] *= -2
        changed = rotated(early, train, held)
        for name in ROTATE:
            if name not in ("long", "history"):
                np.testing.assert_allclose(d[name], changed[name])
        with self.assertRaises(ValueError):
            rotated(early, train[:2], held)

    def test_late_and_early_slots_are_independent_on_the_readout(self):
        from phase4.direction import DOSE, isolate

        mask = np.linspace(0, 1, 192)
        mask /= mask.sum()
        w = np.random.default_rng(23).normal(size=(256, 2))
        field = isolate(mask, w)
        self.assertEqual(field.shape, (4, 128, 12, 16))
        level = np.sqrt(np.mean(field**2, axis=1)).reshape(4, -1)
        np.testing.assert_allclose(level.max(axis=1), DOSE)
        delta = (field.reshape(4, 128, 192) @ mask) @ w[:128]
        gap = delta.cumsum(axis=1)
        self.assertGreater(gap[2, 0], 0)
        self.assertGreater(gap[3, 1], 0)
        self.assertAlmostEqual(gap[2, 1], 0)
        self.assertAlmostEqual(gap[3, 0], 0)
        w[:, 1] = w[:, 0]
        with self.assertRaises(ValueError):
            isolate(mask, w)

    def test_mouth_axis_is_energy_matched_for_the_perturbed_code(self):
        from phase4.direction import DOSE, project
        from phase4.intratick import calibrated_masks

        masks = calibrated_masks(
            np.array([[229.0, 202.0], [289.0, 203.0], [258.0, 260.0]])
        )
        np.testing.assert_allclose(masks.sum(0), 1, atol=1e-5)
        coef = np.random.default_rng(34).normal(size=(256, 2))
        edit, sham = project(masks[:, 0], coef)
        self.assertAlmostEqual(np.sqrt((edit**2).mean(axis=0)).max(), DOSE)
        np.testing.assert_allclose(sham, np.roll(edit, 37, axis=0))
        coef[128:] *= -8
        np.testing.assert_allclose(edit, project(masks[:, 0], coef)[0])
        slope = (edit.reshape(128, 192) @ masks[:, 0]) @ coef[:128]
        self.assertGreater(slope[0] + 0.5 * slope[1], 0)
        with self.assertRaises(ValueError):
            project(masks[:, 0], np.zeros_like(coef))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_effect_check_rejects_scrambled_labels_and_null_response(self):
        import itertools

        import pandas as pd

        from phase4 import direction_report as dr

        records = []
        for job, clip, i, method in itertools.product(
            dr.TRIALS, range(1, 5), range(7), dr.ARMS[1:]
        ):
            value = {"plus": 0.02, "minus": -0.02, "shamUp": 0.002, "shamDown": -0.002}[
                method
            ]
            records.append([job, clip, i, method, value])
        data = pd.DataFrame(records, columns=["job", "clip", "i", "method", "early"])
        data = data.assign(
            late=data.early,
            mirror=data.early,
            straight=data.early,
            before=0.0,
            inside=1.0,
            outside=0.3,
            gap=0.15,
        )
        cost = pd.DataFrame({"ms": [0.005] * 8})
        report, _, _, ok = dr.effects(data, cost)
        self.assertTrue(ok)
        self.assertEqual(report.iloc[0].wins, 112)
        # A probe that moves both samples equally cannot establish isolation.
        slots = []
        for label in dr.SLOT_LABELS:
            a = data[data.method.isin(["plus", "minus"])].copy()
            a["method"] = label + a.method.map({"plus": "Up", "minus": "Down"})
            slots.append(a)
        shared = pd.concat(slots, ignore_index=True)
        self.assertFalse(dr.time_slots(shared, cost, data, cost).selective.any())
        shared.loc[shared.method.str.startswith("earlyOnly"), "late"] = 0.0
        shared.loc[shared.method.str.startswith("lateOnly"), "early"] = 0.0
        shared["straight"] = shared["mirror"] = (shared.early + shared.late) / 2
        self.assertEqual(dr.time_slots(shared, cost, data, cost).selective.sum(), 2)
        with self.assertRaises(ValueError):
            dr.time_slots(shared.assign(gap=0.1), cost, data, cost)
        with self.assertRaises(ValueError):
            dr.effects(data.iloc[1:], cost)
        with self.assertRaises(ValueError):
            dr.effects(data.assign(mirror=0.0), cost)
        data.loc[
            data.job.eq(dr.TRIALS[0]), ["late", "early", "straight", "mirror"]
        ] *= -1
        self.assertFalse(dr.effects(data, cost)[-1])


class DecoderGate(unittest.TestCase):
    def test_require_full_pause_after_speech(self):
        from phase4.display_code import TICK, Gate

        a = np.zeros((23, TICK), dtype=np.int16)
        mute = a.ravel().copy()
        gate = Gate()
        self.assertFalse(any(gate.next(mute)))
        a[0] = 2600
        self.assertEqual(gate.next(a.ravel())[-2:], (False, True))
        a[:] = 0
        a[11] = 255
        self.assertEqual(
            gate.next(a.ravel()), (False, False, False, True, False, False)
        )
        self.assertEqual(gate.next(mute), (False, True, False, False, True, True))
        a[:] = 0
        a[15] = 300
        gate.next(a.ravel())
        self.assertEqual(gate.next(mute)[-2:], (False, True))
        before, after = Gate(), Gate()
        before.active = after.active = True
        a[:] = 0
        a[20:] = 300
        self.assertEqual(before.next(mute), after.next(a.ravel()))
        with self.assertRaises(ValueError):
            gate.next(mute[:-1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_display_overlap_never_mutates_motion(self):
        import torch

        from phase4.display_code import apply

        z = torch.zeros(1, 128, 8, 12, 16, dtype=torch.bfloat16)
        axis = torch.ones(128, 12, 16, dtype=z.dtype)
        front = (False,) * 4 + (True, False)
        back = front[-4:] + (True, True)
        a = apply(z, axis, front, 0, 16)
        b = apply(z, axis, back, 16, 32)
        self.assertTrue(torch.equal(a[:, :, :6], b[:, :, :6]))
        self.assertEqual(a[0, 0, :, 0, 0].tolist(), [0, 0, 0, 0, -1, 0, 0, 0])
        self.assertEqual(b[0, 0, :, 0, 0].tolist(), [0, 0, 0, 0, -1, 0, -1, -1])
        self.assertFalse(z.any())
        self.assertIs(apply(z, axis, (False,) * 6, 0, 32), z)
        with self.assertRaises(ValueError):
            apply(z, axis, front, 0, 8)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_spatial_rotation_preserves_other_modalities(self):
        from collections import Counter

        import torch

        from phase4.space import SCALES, rescale

        pos = torch.arange(72, dtype=torch.bfloat16).reshape(1, 3, 12, 2)
        original = pos.clone()
        simple = SimpleNamespace(
            _prepare_positional_embeddings=lambda positions: positions
        )

        def prepare():
            embed = simple._prepare_positional_embeddings
            return embed(positions=pos), embed(positions=pos[:, :1])

        obj = SimpleNamespace(simple_preprocessor=simple, prepare=prepare)
        log = Counter()
        for arm, pair in SCALES.items():
            with rescale(obj, arm, log):
                for factor in pair:
                    video, cross = obj.prepare()
                    self.assertTrue(torch.equal(video[:, :1], original[:, :1]))
                    self.assertTrue(torch.equal(cross, original[:, :1]))
                    self.assertTrue(
                        torch.equal(
                            video[:, 1:], (original[:, 1:].float() * factor).bfloat16()
                        )
                    )
            self.assertIs(obj.prepare, prepare)
            self.assertEqual(log[arm, "self"], log[arm, "cross"])
            self.assertTrue(torch.equal(pos, original))
        with self.assertRaises(ValueError), rescale(obj, "coarse", log):
            obj.prepare()
        self.assertIs(obj.prepare, prepare)


class BoundedConditioning(unittest.TestCase):
    def test_real_samples_survive_all_arms_and_silence_is_not_filled(self):
        from phase4.continuation import LOOK, SAMPLES, extend

        samples = np.arange(23 * SAMPLES)
        x = np.rint(12000 * np.sin(samples * (2 * np.pi / 247))).astype(np.int16)
        for arm, observed in LOOK.items():
            cut = (16 + observed) * SAMPLES
            source = x[:cut].copy()
            y = extend(source, arm)
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, np.int16)
            np.testing.assert_array_equal(y[:cut], x[:cut])
            np.testing.assert_array_equal(source, x[:cut])
            self.assertFalse(extend(np.zeros_like(source), arm).any())
            if arm in ("pitch3", "mirror3"):
                self.assertTrue(y[cut:].any())
                self.assertEqual(y[-1], 0)
                if arm == "pitch3":
                    self.assertEqual(y[cut], x[cut])
            elif arm != "joint":
                self.assertFalse(y[cut:].any())
        with self.assertRaises(ValueError):
            extend(x, "pitch3")
        with self.assertRaises(ValueError):
            extend(x.astype(float), "joint")

    def test_geometry_restored_when_canceled(self):
        from phase4.continuation import SAMPLES, Completion

        subject = Completion()
        subject.engine = SimpleNamespace()

        def fail(signal):
            self.assertEqual(runner.look, 7)
            self.assertEqual(len(signal), 23 * SAMPLES)
            raise InterruptedError

        runner = SimpleNamespace(
            step=16, look=7, b=SimpleNamespace(position=32), render=fail
        )
        subject.configure(runner, "omit5")
        with self.assertRaises(InterruptedError):
            runner.render(np.zeros(21 * SAMPLES, np.int16))
        self.assertEqual(runner.look, 5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class Locality(unittest.TestCase):
    def test_slow_rotations_preserve_fast_and_temporal_channels(self):
        import torch

        from phase4.space import band_mix

        x = torch.arange(9, dtype=torch.float32).view(1, 1, 9)
        y = x + 3
        grid = [10, 384, 512]
        rates = torch.pi * torch.tensor([0.5, 2.0, 6.0])
        z = band_mix(x, y, rates, grid)
        torch.testing.assert_close(z - x, x.new_tensor([[[0, 3, 3, 0, 2, 2, 0, 0, 0]]]))
        with self.assertRaises(ValueError):
            band_mix(x, y, rates, grid[:1])
        with self.assertRaises(ValueError):
            band_mix(x, y, rates[:1], grid)

    def test_mask_addresses_do_not_carry_across_layers_or_calls(self):
        import torch

        from phase4.depth import GROUPS, depth_type, depths

        cue = depth_type()("cpu")
        from collections import Counter

        cue.trace = Counter()
        cue.applied = Counter()
        cue.regions = cue.materialize((200, 190, 64))
        all_masks = [a.data_ptr() for a in cue.masks]
        self.assertEqual(len(set(all_masks)), 4)
        self.assertEqual(depths("middle8"), tuple(range(20, 28)))

        def run(q, k, v, heads, mask):
            return torch.ones_like(q) * v[0]

        xy = torch.ones(1)
        query = torch.ones(1, 384, 2)
        reads = {}
        for i in depths("tailRamp"):
            cue.index = i
            reads[i] = cue.wrap(run, xy, xy)
        for arm in [*GROUPS, "joint"]:
            cue.prepare(arm, np.zeros((23, 1920), np.int16))
            cue.select("speaking")
            for i, fn in reads.items():
                y = fn(query, xy, xy * 0, 1)
                self.assertEqual(bool(y.any()), i in depths(arm))
            self.assertEqual([a.data_ptr() for a in cue.masks], all_masks)
        self.assertEqual(tuple(sorted(cue.encountered)), depths("tailRamp"))

    def test_release_guard_only_blocks_short_tail_during_onset(self):
        from collections import Counter

        from phase4.depth import LATE, depth_type, depths

        cue = depth_type(True)("cpu")
        cue.trace = Counter()
        cue.applied = Counter()
        cue.regions = cue.materialize((200, 190, 64))
        masks = [a.data_ptr() for a in cue.masks]
        self.assertEqual(len(set(masks)), 8)
        # A second group of silence with less than a full quiet lead.
        for ticks in range(1, 6):
            packet = np.zeros((23, 1920), dtype=np.int16)
            packet[: 8 - ticks] = 2000
            for profile in ("speaking", "onset", "quiet"):
                for arm in (*LATE, "joint"):
                    cue.prepare(arm, packet)
                    self.assertEqual(cue.pending[0], 2)
                    self.assertEqual(cue.length, ticks)
                    cue.select(profile)
                    enabled = profile != "quiet" and not (
                        arm.startswith("hold") and profile == "onset" and ticks < 4
                    )
                    for i, a in enumerate(cue.masks):
                        self.assertEqual(
                            bool(a.any()), enabled and 16 + i * 4 in depths(arm)
                        )
                    self.assertEqual([a.data_ptr() for a in cue.masks], masks)

    def test_four_real_hooks_and_forward_activity(self):
        from collections import Counter

        from phase4.depth import depth_type, depths

        cue = depth_type(compact=True)("cpu")
        cue.trace = Counter()
        cue.applied = Counter()
        cue.regions = cue.materialize((180, 166, 64))
        packet = np.zeros((23, 1920), np.int16)
        packet[18] = 1000
        self.assertEqual(cue.layers, depths("band28"))
        self.assertEqual(len(cue.masks), 1)
        with self.assertRaises(ValueError):
            cue.prepare("tailRamp", packet)
        for arm, expected in (
            ("joint", [0, 0]),
            ("band28", [1, 1]),
            ("hold28", [1, 1]),
            ("leave28", [1, 0]),
        ):
            cue.prepare(arm, packet)
            cue.select("speaking")
            self.assertEqual(cue.masks[0][0].flatten(1).any(1).int().tolist(), expected)


class PortraitValidation(unittest.TestCase):
    def test_transfer_reuses_recording_while_assigning_new_seeds(self):
        import json

        from phase3.panels import CASES
        from phase4.generalization import PORTRAITS, SEED, roster

        raw = json.loads(CASES.read_text())
        panel = roster(raw)
        self.assertEqual(len(panel), 40)
        self.assertEqual([r["who"] for r in panel[:10]], list(PORTRAITS))
        self.assertEqual(len({r["key"] for r in panel}), 40)
        self.assertEqual(
            len({r["seed"] + s for r in panel for _, s in SEED.values()}), 80
        )
        self.assertTrue(
            all(
                r["pcm_sha"] == raw[2 * (i // 10)]["pcm_sha"]
                for i, r in enumerate(panel)
            )
        )
        with self.assertRaises(ValueError):
            roster(raw[1:])

    def test_shadow_image_region_is_separate(self):
        from phase4.body import support

        field = support((250, 218, 44))
        self.assertGreater(field.sum(), 10)
        self.assertFalse((field * field[::-1]).any())
        self.assertFalse(field[:10].any())
        with self.assertRaises(ValueError):
            support((250, 340, 44))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_temporal_gain_preserves_pair_mean_and_history(self):
        import torch

        from phase4.body import AREA, boost

        gain = torch.full((1, 1, 1, AREA, 1), 0.25)
        gain[:, :, :, :40] = 0
        for count in [2, 4, 10, 12]:
            x = torch.arange(count * AREA * 2).float().view(1, -1, 2)
            y = boost(x, gain)
            n = (count - 8 if count > 4 else count) * AREA
            torch.testing.assert_close(y[:, :-n], x[:, :-n])
            p = x[:, -n:].reshape(1, -1, 2, AREA, 2)
            q = y[:, -n:].reshape_as(p)
            torch.testing.assert_close(p.mean(2), q.mean(2))
            torch.testing.assert_close(q.diff(dim=2), p.diff(dim=2) * (1 + gain))
            torch.testing.assert_close(boost(x, gain * 0), x)
        with self.assertRaises(ValueError):
            boost(x[:, :2], gain)


class PlayedIntervals(unittest.TestCase):
    def test_energy_and_delivery_use_independent_clocks(self):
        from phase4.play_cue_score import labels, visible

        pcm = np.zeros((9, 1920), np.int16)
        pcm[[0, 4]] = 2400
        active, quiet, inside = labels(pcm.ravel())
        self.assertEqual(np.flatnonzero(active).tolist(), [0, 4])
        self.assertEqual(np.flatnonzero(quiet).tolist(), [2, 6, 7])
        self.assertEqual(np.flatnonzero(inside).tolist(), [2])
        packets = [[0, 22, 0], [22, 16, 9 * 1920]]
        self.assertEqual(
            visible(packets, pcm.size), {i + 22: i for i in range(9) if i != 2}
        )
        with self.assertRaises(ValueError):
            visible(packets, 8 * 1920)
        with self.assertRaises(ValueError):
            visible([[22, 16, 1]], 1)
        with self.assertRaises(ValueError):
            visible([[22, 16, 1920], [22, 16, 1920]], 3840)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_aborted_selection_does_not_affect_a_second_call(self):
        from collections import Counter
        from unittest.mock import patch

        from phase4.play_cue import PlaybackCue

        with patch("phase3.lip_attention.location", return_value=(256, 206, 70)):
            gate = PlaybackCue("cpu", "call07")
        self.assertEqual(gate.totals, Counter())
        packet = np.zeros((23, 1920), np.int16)
        packet[:4] = 4000

        def early(owner, obs):
            raise TimeoutError

        def finish(owner, obs):
            gate.gate.select("onset")
            return gate.gate.mask.sum().item()

        with self.assertRaises(TimeoutError):
            gate.call("exit7", early, lambda: None, packet)
        self.assertEqual(gate.call("joint7", finish, lambda: None, packet), 0)
        self.assertEqual(gate.call("exit7", finish, lambda: None, packet), 9)
        self.assertEqual(gate.totals["exit7", "packets"], 1)
        self.assertEqual(gate.call("joint7", finish, lambda: None, packet), 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class AnchoredSuffix(unittest.TestCase):
    def test_only_repaired_code_changes_and_saved_grid_is_immutable(self):
        import torch

        from phase4.suffix_anchor import AREA, Trajectory, masks

        fields = masks((280, 216, 64), "cpu")
        for phase in (0, 16):
            trace = Trajectory(phase)
            x = torch.full((1, 12 * AREA, 128), 4.0, dtype=torch.bfloat16)
            for i in range(2):
                trace.update(x, i, None)
            x.zero_()
            self.assertEqual(trace.nbytes, 2 * AREA * 128 * 2)
            target = (9 + phase // 8) * AREA
            for weights in fields.values():
                for j, w in enumerate(weights):
                    y = trace.update(x.clone(), j, weights)
                    self.assertFalse(y[:, :target].any())
                    self.assertFalse(y[:, target + AREA :].any())
                    if w is None:
                        self.assertFalse(y.any())
                    else:
                        torch.testing.assert_close(
                            y[:, target : target + AREA],
                            (w * 4).to(y.dtype).expand(1, AREA, 128),
                        )
                    self.assertTrue(trace.saved[j].eq(4).all())
            self.assertEqual(fields["bothCode"][0].min(), 0)
            self.assertEqual(fields["bothCode"][0].max(), 1)
            torch.testing.assert_close(
                fields["bothCode"][0].mean(), fields["uniformCode"][0].mean()
            )
        with self.assertRaises(ValueError):
            Trajectory(8)

    def test_restore_callback_after_exception(self):
        import sys
        from unittest.mock import patch

        import torch

        from phase4.suffix_anchor import AREA, Trajectory

        def post(a):
            return a

        fake = SimpleNamespace(worker=SimpleNamespace(post_process_latent=post))
        with patch.dict(sys.modules, history=fake):
            with self.assertRaises(TimeoutError), Trajectory(0).install():
                raise TimeoutError
            self.assertIs(fake.worker.post_process_latent, post)
            pair = Trajectory(0)
            with pair.install():
                for n in range(4):
                    fake.worker.post_process_latent(
                        torch.full((1, 12 * AREA, 128), float(n))
                    )
            self.assertEqual([i.mean().item() for i in pair.saved], [1, 3])
            self.assertIs(fake.worker.post_process_latent, post)


class IdleWindow(unittest.TestCase):
    def setUp(self):
        from dataclasses import make_dataclass

        from phase4 import idle_clock as m

        self.m = m
        audio = make_dataclass(
            "Quiet",
            [
                "response_id",
                "epoch",
                "sample_start",
                "pcm",
                "valid_samples",
                "lookahead",
            ],
        )
        batch = make_dataclass("Batch", ["audio", "frames", "compute_seconds"])
        window = make_dataclass(
            "Window", ["batch", "response_start", "speech_samples", "speech_offset"]
        )
        self.a = audio(
            "idle",
            0,
            57 * m.FS,
            np.zeros(16 * m.FS, np.int16),
            16 * m.FS,
            np.zeros(7 * m.FS, np.int16),
        )
        self.f = np.broadcast_to(
            np.arange(16, dtype=np.uint8)[:, None, None, None], (16, 384, 512, 3)
        )
        self.item = window(batch(self.a, self.f, 0.2), 0, 0, 0)
        self.sender = m.Sender("calm7", None)

    def test_audio_and_budget_are_strict(self):
        from dataclasses import replace

        m = self.m
        for args in (
            (1, 0.69, 57, True),
            (-1, 4, 57, True),
            (1, 1, 58, True),
            (1, 1, 57, False),
            (np.nan, 3, 57, True),
        ):
            self.assertFalse(m.available(self.item, *args))
        self.assertTrue(m.available(self.item, 1, 0.710, 57, True))
        for x in (
            replace(self.a, response_id="response"),
            replace(self.a, valid_samples=1),
            replace(self.a, lookahead=self.a.lookahead[:-1]),
            replace(self.a, sample_start=m.FS * 41),
        ):
            with self.assertRaises(ValueError):
                m.reduce_idle(
                    replace(self.item, batch=replace(self.item.batch, audio=x)), (4, 11)
                )
        for key in ("speech_samples", "speech_offset"):
            with self.assertRaises(ValueError):
                m.reduce_idle(replace(self.item, **{key: 1}), (4, 11))
        for ary in (self.a.pcm, self.a.lookahead):
            ary[-1] = 1
            with self.assertRaises(ValueError):
                m.reduce_idle(self.item, (4, 11))
            ary[-1] = 0

    def test_preserve_endpoints_and_local_motion(self):
        m = self.m
        for pair in ((0, 11), (4, 15), (4, 5), (4, 4), (3,), ()):
            with self.assertRaises(ValueError):
                m.visible(pair)
        quiet = m.choose(self.f, "calm7")
        self.assertEqual(quiet, m.choose(self.f, "even7"))
        f = self.f.copy()
        f[3] = 255
        f[12] = 240
        skip = m.choose(f, "calm7")
        self.assertNotIn(skip[0], (3, 4))
        self.assertNotIn(skip[1], (11, 12))
        thin = m.reduce_idle(self.item, skip)
        self.assertEqual(len(thin.batch.audio.pcm), 14 * m.FS)
        self.assertEqual(self.a.valid_samples, 16 * m.FS)
        self.assertEqual(tuple(thin.batch.frames[:, 0, 0, 0]), m.visible(skip))
        self.assertEqual(self.sender.map_tick(62), 62)
        self.sender.issued = {"model": 57, "omit": skip}
        positions = [self.sender.map_tick(i) - 57 for i in range(57, 72)]
        self.assertEqual(positions, [*m.visible(skip), 16])
        self.assertEqual(self.sender.map_tick(73), 73)
        self.assertEqual(self.sender.map_tick(56), 56)

    @unittest.skipUnless(
        importlib.util.find_spec("av") and importlib.util.find_spec("video_codec"),
        "private H.264 replay environment",
    )
    def test_the_encoder_advances_by_pictures_and_the_worker_by_model_ticks(self):
        import io

        import av

        from phase3.cadence import packet

        chain = None
        encoded = bytearray()
        for i, n in enumerate((16, 14, 16, 16)):
            if chain:
                self.assertEqual(chain.shown, 16 * i - (2 if i > 1 else 0))
            coded, chain = packet(
                self.f[:n].copy(), 57 + i * 16, chain, span=4, quiet_trim=16 - n
            )
            while coded:
                length = int.from_bytes(coded[:4], "big")
                encoded.extend(coded[4 : 4 + length])
                coded = coded[4 + length :]
        self.assertIsNone(chain)
        with av.open(io.BytesIO(encoded), format="h264") as src:
            self.assertEqual(sum(1 for _ in src.decode(video=0)), 62)
        with self.assertRaises(ValueError):
            packet(self.f[:14], 57, None, span=4)

    def test_superseded_idle_encode_cannot_shorten_a_replacement(self):
        from unittest.mock import patch

        m = self.m
        sender = self.sender
        sender.call = SimpleNamespace(
            buffer=SimpleNamespace(epoch=7, samples=[0], position=0),
            arrivals=SimpleNamespace(epoch=6, times={1: 23.0}),
        )
        for i in range(20, 41):
            sender.receipt.observe(i, 24 + (i - 40) * 0.04)
        with patch.object(m.time, "monotonic", return_value=24.01):
            self.assertIsNone(sender.propose(self.item, started=False, stalled=False))
            sender.call.arrivals.epoch = 7
            self.assertIsNone(sender.propose(self.item, started=True, stalled=False))
            self.assertIsNone(sender.propose(self.item, started=False, stalled=True))
            self.assertEqual(
                sender.propose(self.item, started=False, stalled=False), (4, 11)
            )
            self.assertEqual(sender.map_tick(62), 62)
            self.assertIsNone(sender.propose(self.item, started=True, stalled=False))
            self.assertIsNone(sender.accept(57))
            self.assertEqual(
                sender.propose(self.item, started=False, stalled=False), (4, 11)
            )
            self.assertEqual(sender.accept(57)["model"], 57)
            self.assertEqual(sender.map_tick(62), 63)
            self.assertIsNone(sender.propose(self.item, started=False, stalled=False))
            self.assertEqual(sender.attempts, 2)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
class TimeEvidence(unittest.TestCase):
    def test_timing_counts_include_grid_specific_tail(self):
        from phase4.efficiency import expected_blocks

        self.assertEqual(expected_blocks("short"), 158)
        self.assertEqual(expected_blocks("cuelast"), 160)
        for job in ("cuefresh", "cuethin"):
            self.assertEqual(expected_blocks(job), 152)

    def test_native_cannot_change_the_source_or_count_a_second_record_twice(self):
        from phase4 import origin_report as q

        matched = [
            {
                "key": k,
                "shift": i,
                "seed": 10 + i,
                "offset": i,
                "pause": 22,
                "cut": 37,
                "portrait": "portrait",
                "stress": True,
                "reference": "source",
                "first_ticks": 23,
                "ms": [60] * 8,
                "method": "joint",
            }
            for k in q.CASES
            for i in q.OFFSETS
        ]
        proposals = [
            dict(a, first_ticks=39, ms=[120] * 4, method=m)
            for a in matched
            for m in ("native", "adaptive")
        ]
        q.validate_roster(proposals, matched, 32)
        for field, change in (
            ("reference", "other"),
            ("cut", 35),
            ("seed", 999),
            ("first_ticks", 23),
            ("ms", [10] * 5),
            ("method", "native"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                q.validate_roster(
                    [*proposals[:-1], dict(proposals[-1], **{field: change})],
                    matched,
                    32,
                )
        with self.assertRaises(ValueError):
            q.validate_roster(proposals, matched + [matched[0]], 32)
        with self.assertRaises(ValueError):
            q.validate_roster(proposals[2:], matched, 32)

    def test_quiet_duration_uses_presentation_time_and_stops_at_a_lost_reading(self):
        from phase4 import repeated_report as q

        shown, ms, quiet, active, first, last = q.windows()
        self.assertEqual((len(shown), ms.sum(), ms[quiet].sum()), (737, 30_720, 16_960))
        self.assertEqual(tuple(v.sum() for v in (active, first, last)), (236, 35, 31))
        self.assertFalse(np.any(quiet & active))
        pos = next(
            i
            for i in np.flatnonzero(ms == 80)
            if quiet[i : i + 3].all() and i + 3 < len(ms)
        )
        series = np.zeros(q.N * 32)
        series[shown[pos : pos + 3]] = 0.09
        a, b, c = list(q.measure(series))
        self.assertEqual((a["long"], b["long"], c["long"]), (160, 160, 0))
        self.assertEqual(b["first"], 35)
        series[shown[pos + 1]] = np.nan
        b = list(q.measure(series))[1]
        self.assertEqual((b["above"], b["long"], b["lost"]), (120, 0, 1))

    @staticmethod
    def idle_trial(mode="calm7"):
        edit = mode != "joint7"
        marks = [0, 25, 41, 57, 73, 89]
        keep = [i for i in range(105) if not edit or i not in (61, 68)]
        presented = [i for n, i in enumerate(keep) if n % 25 != 24][1:]
        packets = []
        wire = {
            "attempts": int(edit),
            "edit": {"model": 57, "omit": [4, 11], "elapsed": 0.6, "through": 1.11}
            if edit
            else None,
            "model": marks,
            "hashes": ["f" * 64 for _ in marks],
            "kept": keep,
            "shown": presented,
            "change": [0.2] * len(presented),
            "face": [0.1] * len(presented),
        }
        for i in marks:
            n = 25 if not i else 14 if edit and i == 57 else 16
            at = keep.index(i)
            packets.append([at, n, n * 1920 if i >= 73 else 0, at * 960, 0])
        return {
            "name": "math",
            "phase": 4,
            "mode": mode,
            "packets": packets,
            "wire_seams": wire,
        }

    def test_retiming_preserves_onset_and_keeps_the_next_join_in_the_window(self):
        from phase4 import idle_report as q

        turns = [self.idle_trial(m) for m in q.MODES]
        wire = turns[2]["wire_seams"]
        wire["face"][wire["shown"].index(73)] = 5.0
        comparison = list(q.record(q.JOBS[0], turns))
        self.assertEqual([r["removed"] for r in comparison], [0, 2, 2])
        self.assertTrue(
            all(
                r["on_target"] and r["raw_speech"] and r["same_interval"]
                for r in comparison
            )
        )
        self.assertEqual(comparison[2]["face"], 5)
        for key, value in (("model", 73), ("through", 1.05), ("omit", [5, 10])):
            turn = self.idle_trial()
            turn["wire_seams"]["edit"][key] = value
            with self.assertRaises(ValueError):
                q.ledger(turn)
        turn = self.idle_trial()
        turn["packets"][3][2] = 1920
        with self.assertRaises(ValueError):
            q.ledger(turn)
        turn = self.idle_trial()
        turn["wire_seams"]["shown"][55] += 1
        with self.assertRaises(ValueError):
            q.ledger(turn)

    def test_protected_scan_compares_the_same_turn_and_requires_clean_cuts(self):
        import pandas as pd

        from phase4 import lookup_report as q

        tables = {}
        for prefix in ("safe", "scan"):
            safe = prefix == "safe"
            turns = []
            cuts = []
            scans = []
            for mode in q.STAGING["modes"]:
                for phase in range(0, 32, 4):
                    for case in ("math", "answer", "search", "cut"):
                        k = {
                            "case": "answer" if case == "cut" else case,
                            "mode": mode,
                            "phase": phase,
                        }
                        scans.append(
                            dict(
                                k,
                                job=prefix + ("cut" if case == "cut" else "turn"),
                                forced=10 if safe else 220,
                                objects=100 * int(safe),
                                cleanup=3,
                                freeze=0.2,
                            )
                        )
                        if case == "cut":
                            cuts.append(
                                dict(
                                    k,
                                    cut_error=1 if safe else 30,
                                    gap=0,
                                    old_motion=30,
                                    sound_after_mute=0,
                                    late_speech_packets=0,
                                )
                            )
                        else:
                            turns.append(dict(k, gaps=0, late=0))
            for k, v in (("turns", turns), ("cuts", cuts), ("scans", scans)):
                tables[prefix + "_" + k] = pd.DataFrame(v)
        self.assertTrue(q.compare_scans(tables.__getitem__).passed.all())
        tables["safe_cuts"].loc[0, "sound_after_mute"] = 1
        self.assertEqual(q.compare_scans(tables.__getitem__).passed.sum(), 2)
        tables["safe_scans"].loc[0, "phase"] = 70
        with self.assertRaises(ValueError):
            q.compare_scans(tables.__getitem__)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
class TimelineCalibration(unittest.TestCase):
    def test_three_epochs_recover_the_two_injected_shifts(self):
        from phase4 import long_sync as test

        rng = np.random.default_rng(49)
        obs = rng.standard_normal((764, 18))
        real = np.roll(obs, -1, axis=0)
        with self.assertRaises(ValueError):
            list(test.estimate(obs, np.ones(764), real[1:]))
        scores = list(test.estimate(obs, np.ones(764), real))
        self.assertEqual(len(scores), 12)
        for panel in test.SECTIONS:
            diff = {s["injected"]: s for s in scores if s["panel"] == panel}
            for offset in (-120, 0, 120):
                self.assertEqual(diff[offset]["lag_ms"], offset - 40)
                self.assertEqual(diff[offset]["best"], 0)
            self.assertGreater(diff[2920]["best"], 0.5)
        indices = test.holds()
        self.assertEqual(len(set(indices)), 737)
        self.assertTrue(np.all(np.diff(indices) >= 0))
        np.testing.assert_equal(
            np.where(indices != np.arange(768))[0], np.arange(10, 768, 25)
        )

    def test_calibrated_timing_rejects_duplicates_and_missing_checks(self):
        from itertools import product

        import pandas as pd

        from phase4 import lineage_report as lr

        rows = [
            {
                "key": k,
                "method": m,
                "panel": p,
                "injected": shift,
                "windows": 16,
                "job": job,
                "lag_ms": shift if shift != 2920 else -240,
                "distance": float(shift != 0) + float(shift == 2920),
                "best": float(shift == 2920),
                "separation": 0.5,
            }
            for job in lr.JOBS
            for k, m, p, shift in product(
                lr.tr.PEOPLE,
                lr.STUDIES[job],
                lr.long_sync.SECTIONS,
                [-120, 0, 120, 2920],
            )
        ]
        d = pd.DataFrame(rows)
        ok = lr.alignment(d)
        self.assertTrue(ok.hit.eq(2).all())
        self.assertTrue(ok.wrong.all())
        for changed in (d.iloc[1:], pd.concat([d, d[:1]]), d.assign(windows=0)):
            with self.assertRaises(ValueError):
                lr.alignment(changed)
        d.loc[0, "lag_ms"] = -240
        self.assertEqual((lr.alignment(d).hit == 1).sum(), 1)

    def test_increasing_the_join_penalty_does_not_move_linear_features(self):
        from phase4.tangent import penalty

        a = penalty(1)
        b = penalty(1, boundary=4)
        np.testing.assert_allclose(b @ np.arange(9), 0, atol=1e-12)
        np.testing.assert_allclose(b.sum(axis=1), 0, atol=1e-12)
        values = np.r_[0.0, 0.0, np.arange(1, 8)]
        self.assertLess(abs(1 + (b @ values)[0]), abs(1 + (a @ values)[0]))
        with self.assertRaises(ValueError):
            penalty(1, boundary=-0.4)


class ShoulderAblations(unittest.TestCase):
    def test_new_panel_methods_are_bound_at_construction(self):
        from phase4.depth import CHECKS, NewPhase

        for job, names in CHECKS.items():
            candidate = NewPhase(job)
            self.assertEqual(set(candidate.calls), set(names))
            self.assertEqual(candidate.calls["hold28"], 0)

    def test_decoder_controls_remove_only_registered_stages(self):
        from phase4.isolate import METHODS, configure_output

        def fake():
            return SimpleNamespace(
                appearance="anchor", exposure="light", weights="bridge"
            )

        for m in METHODS:
            r = fake()
            configure_output(r, m)
            self.assertEqual(r.appearance is not None, m in ("joint", "noExposure"))
            self.assertEqual(r.exposure is not None, m in ("joint", "noAnchor"))
            self.assertEqual(r.weights is not None, m not in ("noOutput", "fullInput"))
        with self.assertRaises(ValueError):
            configure_output(fake(), "skip")

    def test_oracle_limits_extra_look_to_the_front(self):
        import gc
        import weakref

        from phase4.isolate import Isolate

        class Toy:
            step = 16
            look = 7
            cursor = SimpleNamespace(pcm=b"")
            appearance = exposure = weights = object()

            def render(self, signal):
                self.cursor = SimpleNamespace(
                    pcm=np.ones(16 * 1920 if not len(self.cursor.pcm) else 0)
                )
                return len(signal) // 1920

        study = Isolate()
        r = Toy()
        study.configure(r, "fullInput")
        for n in [39, 23, 39, 23]:
            self.assertEqual(r.render(np.zeros(n * 1920)), n)
        with self.assertRaises(ValueError):
            r.render(np.zeros(23 * 1920))
        self.assertEqual(study.verify()["fullInput"], {"7": 2, "23": 2})
        weak = weakref.ref(r)
        with unittest.mock.patch.object(gc, "collect", side_effect=AssertionError):
            del r
            self.assertIsNone(weak())

    def test_cap_removes_both_ends_of_each_span(self):
        from phase4.span import SPANS, offsets

        for length in (66, 79, 91):
            for k in range(25):
                t = offsets(k, length)
                self.assertGreater(len(t), 10)
                self.assertTrue(
                    all(
                        (i + 89 + k + dt) % 25 != 24 and i + dt < length
                        for i in t
                        for dt in (0, *SPANS)
                    )
                )

    def test_mask_location_uses_only_reference(self):
        from phase4.harmonic import mask

        for p in [(208, 230, 86), (240, 208, 47)]:
            w = mask(p)
            self.assertEqual(w.shape, (12, 16, 1))
            self.assertGreater(w.sum(), 5)
            self.assertTrue(np.all(w * w[::-1] == 0))
            self.assertFalse(w[int(p[1] / 32)].any())
        with self.assertRaises(ValueError):
            mask((50, 380, 100))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_change_never_reads_or_updates_the_other_half(self):
        import torch

        from phase4.harmonic import TOKENS as n
        from phase4.harmonic import change, mask

        w = torch.as_tensor(mask((220, 204, 52)))
        rng = torch.Generator().manual_seed(708)
        for right in (False, True):
            i = 8 * n if not right else 10 * n
            field = np.s_[:, i : i + 2 * n, :128]
            for projected in (False, True):
                x = torch.randn((1, 12 * n, 256), generator=rng)
                a = change(x, right, w, 0.30, projected)
                d = a - x
                self.assertGreater(torch.norm(d).item(), 0)
                before = x[field].view(2, n, 128)
                after = a[field].view(2, n, 128)
                torch.testing.assert_close(before.mean(0), after.mean(0))
                d[field] = 0
                self.assertEqual(torch.count_nonzero(d), 0)
                z = torch.full_like(x, float("nan"))
                z[field] = x[field]
                b = change(z, right, w, 0.30, projected)
                self.assertTrue(torch.equal(a[field], b[field]))
                if not projected:
                    torch.testing.assert_close(
                        after[1] - after[0],
                        (before[1] - before[0]) * (1 + 0.3 * w.view(n, 1)),
                    )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_displacement_projection_rejects_constant_and_preserves_planar_shift(self):
        import torch

        from phase4.harmonic import axis

        w = torch.ones(12, 16, 1)
        y, x = torch.meshgrid(torch.arange(12.0), torch.arange(16.0), indexing="ij")
        ramp = torch.stack([y, x], dim=2)
        delta = torch.tensor([0.5, -0.2]).expand_as(ramp)
        self.assertTrue(axis(ramp * 0, delta, w).eq(0).all())
        torch.testing.assert_close(axis(ramp, delta, w), delta / 1.01)


@unittest.skipUnless(importlib.util.find_spec("torch"), "projection tensors")
class ProjectionPack(unittest.TestCase):
    def test_projection_layout_and_sampler_hooks(self):
        import torch

        from phase4.matrix_probe import PROJECTIONS, Joint

        module = SimpleNamespace(
            **{f"to_{i}": torch.nn.Linear(8, 8, dtype=torch.bfloat16) for i in "qkv"}
        )
        with torch.inference_mode():
            for i, m in enumerate((module.to_q, module.to_k, module.to_v)):
                m.weight.copy_(torch.eye(8) * (i + 1))
                m.bias.fill_(i)
            x = torch.arange(40, dtype=torch.bfloat16).reshape(1, 5, 8)
            p = Joint(module)
            ref = p.run(x, "bf16")
            for method in PROJECTIONS:
                parts = p.run(x, method)
                self.assertEqual(len(parts), 3)
                self.assertEqual(
                    parts[-1].is_contiguous(), method in ("bf16", "qkvCopy")
                )
                for actual, expected in zip(parts, ref, strict=True):
                    self.assertTrue(torch.equal(actual, expected))
            with (
                module.to_v.register_forward_hook(lambda m, x, y: y),
                self.assertRaises(ValueError),
            ):
                Joint(module)
            with self.assertRaises(ValueError):
                p.run(x, "approx")


class SelectIdleAfterDecode(unittest.TestCase):
    def test_picker_uses_only_local_picture_pairs(self):
        from phase4.decimate import select

        def step(i, j):
            self.assertTrue(0 <= i < j <= 15)
            return j - i, j - i, 0

        def still(i, j):
            return 0, 0, 0

        self.assertEqual(select(0, still), (4, 11))
        self.assertIsNone(select(8, still))
        self.assertIsNone(select(0, step))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_dispatch_uses_model_ticks_instead_of_shortened_media_ticks(self):
        from phase4.idle_report import dispatch_events

        turn = {
            "packets": [[0, 25, 0], [25, 14, 0], [39, 16, 100]],
            "wire_seams": {"model": [0, 25, 41]},
            "events": [{"event": "sent_speech", "sent": 57 * 1920}],
        }
        dispatch_events(turn)
        with self.assertRaises(ValueError):
            dispatch_events(
                {**turn, "events": [{"event": "sent_speech", "sent": 55 * 1920}]}
            )
        with self.assertRaises(ValueError):
            dispatch_events({**turn, "wire_seams": {"model": [0, 25]}})
        with self.assertRaises(ValueError):
            dispatch_events(
                {**turn, "packets": [[0, 25, 0], [25, 14, 0], [41, 16, 100]]}
            )


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
class PackedSpeedGate(unittest.TestCase):
    def test_small_error_disqualifies_fast_contiguous_pack(self):
        from itertools import product

        import pandas as pd

        from phase4 import matrix_report as m

        acc = []
        times = []
        for layer, method, step in product(m.SITES, m.PROJECTIONS, range(4)):
            site = {"width": 512, "layer": layer, "method": method, "step": step}
            count = int(m.video_block_tokens(512, 384) * (3, 1, 0.5, 0.5)[step])
            acc.append(dict(**site, rows=count, match=True, peak=0.0, relative=0.0))
            times.extend(
                dict(**site, repeat=i, ms=2 if method == "bf16" else 1)
                for i in range(12)
            )

        def eligible():
            _, out = m.score(
                pd.DataFrame(acc), pd.DataFrame(times), widths=(512,), project=True
            )
            return list(out.loc[out.eligible, "method"])

        self.assertEqual(eligible(), ["qkvCopy"])
        acc[-1].update(match=False, peak=0.0001, relative=0.00001)
        self.assertEqual(eligible(), [])
        times.pop()
        with self.assertRaises(ValueError):
            eligible()


class ProvisionalVideo(unittest.TestCase):
    def test_only_remaining_queries_and_never_outside_one_block(self):
        from phase4.provisional import forecast

        self.assertEqual(
            [forecast(tick, 8) for tick in range(0, 32, 8)], [8, 24, 16, 8]
        )
        for offset in (8, 16, 24):
            size = 8
            self.assertEqual(offset + forecast(offset, size), 32)
        for bad in ((8, 16), (12, 8), (-8, 8), (32, 8)):
            with self.assertRaises(ValueError):
                forecast(*bad)

    def test_collection_trace_restores_handlers_on_failure(self):
        import gc

        from phase4.service import Trace

        saved = tuple(gc.callbacks)
        t = Trace("clip", 11, "plainGC")
        for n in range(6):
            self.assertEqual(t.timed(int, "3"), 3)
        self.assertEqual([r["tick"] for r in t.readings if r["injected"]], [64])
        self.assertGreaterEqual(t.readings[4]["major"], 1)
        with self.assertRaises(ValueError):
            t.timed(int, "q")
        self.assertEqual(tuple(gc.callbacks), saved)
        other = Trace("clip", 3, "quietGC")
        for _ in range(6):
            other.timed(int, "9")
        self.assertFalse(any(r["injected"] for r in other.readings))

    def test_rolling_context_belongs_only_to_requested_variant(self):
        from phase4.provisional import Rolling

        old = SimpleNamespace(step=8, look=7, quarter_fill=None)
        new = SimpleNamespace(step=8, look=7, quarter_fill=None)
        Rolling("qstale").configure(old, "stale8")
        Rolling("qreach").configure(new, "rolling8")
        self.assertEqual(old.quarter_fill, "qDraft")
        self.assertIsNone(new.quarter_fill)
        with self.assertRaises(ValueError):
            Rolling("qreach").configure(new, "stale8")
        with self.assertRaises(ValueError):
            Rolling("qstale").configure(SimpleNamespace(step=8, look=15), "stale8")

    def test_replicate_seed_cannot_move_without_rest_control(self):
        from phase4.trajectory import roster

        self.assertEqual(roster("guardseed"), roster("restseed"))
        self.assertEqual(roster("guardseed")[:2], roster("rollgate")[:2])
        self.assertNotEqual(roster("guardseed")[2], roster("rollgate")[2])


class RightHandCondition(unittest.TestCase):
    def test_visible_samples_are_invariant(self):
        from phase4.continuation import BODY, condition
        from phase4.continuation import SAMPLES as unit

        a = np.arange(23 * unit, dtype=np.int16)
        for arm in BODY[1:-1]:
            y = condition(a, arm)
            self.assertEqual(len(y), 39 * unit)
            np.testing.assert_array_equal(y[: len(a)], a)
            self.assertFalse(np.shares_memory(a, y))
            with self.assertRaises(ValueError):
                condition(y, arm)
        np.testing.assert_array_equal(
            condition(a, "pastTail")[-16 * unit :], a[-16 * unit :]
        )
        np.testing.assert_array_equal(
            condition(a, "reverseTail")[-16 * unit :], a[-16 * unit :][::-1]
        )
        np.testing.assert_array_equal(
            condition(a, "shortTail")[-16 * unit :],
            np.tile(a[-7 * unit :], 3)[: 16 * unit],
        )
        a[-4 * unit :] = 0
        self.assertFalse(condition(a, "voicedTail")[len(a) :].any())
        self.assertTrue(condition(a, "pastTail")[len(a) :].any())
        with self.assertRaises(ValueError):
            condition(a, "fullCue")

    def test_next_half_uses_real_samples(self):
        from phase4.continuation import BODY, DraftSignal
        from phase4.continuation import SAMPLES as unit

        class Render:
            step, look = 16, 7

            def __init__(self):
                self.cursor = SimpleNamespace(pcm=np.zeros(0, np.int16))

            def render(self, signal):
                if signal.size != (self.step + self.look) * unit:
                    raise ValueError("Internal length")
                self.cursor.pcm = (
                    signal[: 16 * unit] if not self.cursor.pcm.size else signal[:0]
                )
                return signal

        for arm in BODY:
            r = Render()
            t = DraftSignal()
            t.configure(r, arm)
            original = np.arange(39 * unit, dtype=np.int16)
            for _ in range(2):
                length = 39 if arm == "fullCue" else 23
                self.assertEqual(r.look, length - 16)
                if arm != "fullCue":
                    with self.assertRaises(ValueError):
                        r.render(original)
                first = r.render(original[: length * unit])
                np.testing.assert_array_equal(first[: 23 * unit], original[: 23 * unit])
                np.testing.assert_array_equal(r.cursor.pcm, original[: 16 * unit])
                self.assertEqual(r.look, 7)
                arriving = -original[16 * unit :]
                np.testing.assert_array_equal(r.render(arriving), arriving)
                self.assertEqual(len(r.cursor.pcm), 0)

    def test_no_split_packet_is_faster_than_the_recorded_return(self):
        import pandas as pd

        from phase4 import boot, boot_report

        cost = pd.DataFrame(
            [
                dict(
                    job=j,
                    backend=1.0,
                    original=1.0,
                    **dict.fromkeys(boot.INTERVALS, 2.0),
                )
                for j in boot.SOURCES
            ]
        )
        reps = pd.DataFrame(
            [
                {
                    "job": j,
                    "first": (1.0 if j == "open16" else 2.0),
                    "total": 2.0,
                    "wall": 3.0,
                    "i": i,
                }
                for j in boot.SOURCES
                for i in range(boot.TRIALS)
            ]
        )
        s = boot_report.check(cost, reps)
        self.assertEqual(s.loc["open16", "prep"], 2 * len(boot.INTERVALS))
        for patch in ({"wall": 1.0}, {"first": 2.0}):
            with self.assertRaises(ValueError):
                boot_report.check(cost, reps.assign(**patch))
        with self.assertRaises(ValueError):
            boot_report.check(cost, reps.iloc[1:])


@unittest.skipUnless(importlib.util.find_spec("torch"), "tensor test")
class ReceivedKeys(unittest.TestCase):
    def test_only_the_provisional_suffix_is_masked(self):
        import torch

        from phase4.harmonic import mask
        from phase4.observed import FIELD, LAYERS, Received

        region = torch.tensor(mask((246, 214, 69)))
        maps = (region, region.flip(0))
        f = Received("cpu")
        q = torch.zeros(1, 3 * FIELD, 8)
        k = torch.zeros(1, 96, 8)
        v = k.clone()
        v[:, 80:] = 6
        original = torch.ones_like(q)
        i = 4 * LAYERS[0] + 2

        def response():
            return f((0, i), q, k, v, 2, original)

        self.assertTrue(response().equal(original))
        for arm in (
            "joint",
            "fullRead",
            "aboveRead",
            "bodyRead",
            "frontRead",
            "uniformRead",
        ):
            f.select(arm, maps)
            a = response()
            self.assertTrue(a[:, :-FIELD].equal(original[:, :-FIELD]))
            self.assertTrue(original.eq(1).all())
            if arm in ("joint", "fullRead"):
                torch.testing.assert_close(a, original)
                continue
            self.assertLess(a.min().item(), 0.05)
            torch.testing.assert_close(
                a[:, -FIELD:], (1 - f.gate.float()).expand(-1, -1, 8)
            )
            if arm == "frontRead":
                self.assertTrue(a[:, -FIELD // 2 :].eq(1).all())
            if arm == "bodyRead":
                self.assertTrue(a[:, -FIELD:].view(4, 12, 16, 8)[:, :8].eq(1).all())
            if arm == "uniformRead":
                self.assertTrue(a[:, -FIELD:].eq(0).all())
        self.assertTrue(f((0, i + 1), q, k, v, 2, original) is original)
        sub = q[:, : FIELD // 2]
        self.assertTrue(f((0, i), sub, k, v, 2, sub) is sub)
        self.assertTrue(f((0, 2), q, k, v, 2, original) is original)
        with self.assertRaises(ValueError):
            f((0, i), q, k[:, :80], v[:, :80], 2, original)


class CrossedEvidence(unittest.TestCase):
    def test_torso_requires_the_same_intervals(self):
        import pandas as pd

        from phase4.crossed_report import ARMS, pack_body

        steps = pd.DataFrame(
            [
                {
                    "key": "p",
                    "shift": 6,
                    "tick": i,
                    "method": arm,
                    "new": np.nan if arm == "joint" and i == 1 else v,
                }
                for arm in ARMS
                for i, v in enumerate((0.1, 0.9, 0.3))
            ]
        )
        result = pack_body(steps)
        self.assertTrue(result.seen.eq(2).all())
        np.testing.assert_allclose(result.torso, 0.2)
        with self.assertRaises(ValueError):
            pack_body(steps.iloc[:-1])

    @staticmethod
    def fake_panel(schedule):
        import pandas as pd

        from phase4 import crossed_report as test

        # Artificial clocks, never included in the experiment log.
        ratings = []
        timings = []
        for job, (ref, steps, names) in schedule.items():
            shift, seed = test.SEED[ref]
            for person in range(1, 11):
                for case in range(1, 5):
                    for name in names:
                        native = name == "adaptive"
                        arm = test.adaptive_name(job, steps) if native else name
                        row = {
                            "key": f"case-{case}-call{person:02}",
                            "method": arm,
                            "shift": shift,
                            "job": job,
                        }
                        ratings.append(
                            {
                                **row,
                                "seed": seed + case * 100 + person,
                                "technical": 58,
                                "larger": 62,
                                "missing": 0,
                                "first_n": 7,
                                "reference_n": 20,
                                "active_n": 8,
                                "missed_active": 0,
                                "suppressed": 0,
                                "sustained": 0,
                                "above_ms": 0,
                                "false_open": 0,
                                "quiet_n": 10,
                                "available": 320,
                                "lag_ms": 0,
                                "distance": 10,
                                "head": 0.45,
                                "torso": 0.22,
                                "excursion": 0.11,
                                "total": 8,
                                "flow_steps": 8,
                                "seen": 8,
                                "tracked": 8,
                                **dict.fromkeys(test.COUNTS, 0),
                            }
                        )
                        timings.extend(
                            [
                                {
                                    **row,
                                    "block": i,
                                    "front": 900 if native else 301,
                                    "back": 0 if native else 170,
                                }
                                for i in range(5)
                            ]
                        )
        return pd.DataFrame(ratings), pd.DataFrame(timings)

    def test_solver_controls_and_contributions(self):
        from phase4 import solver_grid as sg
        from phase4 import solver_report as sr

        self.assertEqual(sg.levels("gridbearly"), (1, 0.98125, 0.909375, 0))
        self.assertEqual(sg.levels("gridalate"), (1, 0.909375, 0.421875, 0))
        self.assertEqual(sg.levels("gridabare"), (1, 0.909375, 0))
        d, t = self.fake_panel(sr.DESIGNS)
        t.loc[:, "front"] = t.method.map(
            {"base4": 900, "late": 700, "early": 650, "bare": 500, "base2": 510}
        )
        tables = {
            "solver_clips": d[~d.job.isin(sr.PRIOR)].drop(columns=sr.MOTION),
            "solver_clocks": t[~t.job.isin(sr.PRIOR)],
            "solver_body": d[sr.KEYS + sr.MOTION].copy(),
            "cross_turns": d[d.job.isin(sr.PRIOR)],
            "cross_service": t[t.job.isin(sr.PRIOR)],
        }
        results, effects = sr.check(tables.get)
        self.assertFalse(results.loc[("transfer", "late"), "passes"])
        self.assertEqual(results.loc[("case 3", "early"), "n"], 16)
        np.testing.assert_allclose(
            effects.loc[("transfer", "p50")], [-175, -225, 50, 10, -390]
        )
        tables["solver_body"].loc[1, "tracked"] = 7
        with self.assertRaises(ValueError):
            sr.check(tables.get)

    def test_bad_candidate_not_saved_by_global_median(self):
        from phase4 import crossed_report as test

        d, t = self.fake_panel(test.SCHEDULE)
        keys = d.method.eq("hold28") & d.key.eq("case-1-call08")
        d.loc[keys, "active_miss"] = 1
        t.loc[t.method.eq("joint").idxmax(), "front"] = 641
        info, cost = test.validate(d, t)
        comparison = test.summarize(info, cost)
        self.assertTrue(comparison.p50.loc["hold28"] < 500)
        self.assertFalse(comparison.passes.loc["hold28"])
        self.assertEqual(comparison.late.loc["joint"], 1)
        self.assertFalse(comparison.passes.loc["joint"])
        with self.assertRaises(ValueError):
            test.validate(d.iloc[1:], t)
        with self.assertRaises(ValueError):
            test.validate(d.assign(seed=d.seed + 1), t)


class DecoderReplayOwnership(unittest.TestCase):
    def test_speculative_quiet_block_cannot_be_treated_as_a_half(self):
        from phase4.decode_graph import DecoderStudy

        class Quiet:
            cursor = SimpleNamespace(decoder_context=object())

            def decode_window(self, decode, z, start, end, decoder, **kw):
                self.ends.extend([16, 32])
                yield (start, end)

        study = DecoderStudy()
        state = Quiet()
        state.ends = []

        def apply(end):
            return list(
                study.decode(
                    lambda: state, None, None, None, 0, end, None, generator=None
                )
            )

        self.assertEqual(apply(32), [(0, 32)])
        self.assertEqual(state.ends, [16, 32])
        self.assertEqual((study.first, study.silent_pairs), (0, 1))
        with self.assertRaises(ValueError):
            apply(24)
        self.assertFalse(study.records)
        state.cursor.decoder_context = None
        self.assertEqual(apply(16), [(0, 16)])
        self.assertEqual((study.first, study.silent_pairs), (1, 1))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "tensor test")
    def test_each_boundary_survives_later_replays(self):
        import torch

        from phase4.decode_graph import Recorded

        x = Recorded.__new__(Recorded)
        x.decoder = object()
        x.generator = object()
        x.replays = 0
        x.slots = [torch.zeros(2) for _ in range(5)]
        x.image = torch.zeros(2)
        x.boundary = torch.zeros(2)

        def replay():
            x.boundary.copy_(sum(x.slots))
            x.image.copy_(x.slots[0])

        x.graph = SimpleNamespace(replay=replay)
        values = [torch.full((2,), i + 1.0) for i in range(5)]
        image, saved = x.replay(values, x.decoder, x.generator)
        self.assertTrue(torch.equal(image, values[0]))
        for v in values:
            v.add_(1)
        _, current = x.replay(values, x.decoder, x.generator)
        self.assertTrue(torch.equal(saved, torch.full((2,), 15.0)))
        self.assertTrue(torch.equal(current, torch.full((2,), 20.0)))
        self.assertEqual(x.replays, 2)
        for bad in (
            values[1:],
            [torch.zeros(1), *values[1:]],
            [v.half() for v in values],
        ):
            with self.assertRaises(ValueError):
                x.replay(bad, x.decoder, x.generator)
        with self.assertRaises(ValueError):
            x.replay(values, object(), x.generator)
        self.assertEqual(x.replays, 2)
        x.generator = torch.Generator().manual_seed(0)
        fresh = torch.Generator().manual_seed(928)
        before = fresh.get_state()
        x.replay(values, x.decoder, fresh)
        self.assertEqual(x.replays, 3)
        self.assertTrue(torch.equal(fresh.get_state(), before))
        with self.assertRaises(ValueError):
            x.replay(values, x.decoder, SimpleNamespace(device="other"))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_replay_counts_and_worst_deadline(self):
        import json

        import pandas as pd

        from phase3 import panels
        from phase4 import decode_report as audit

        cases = json.loads(panels.CASES.read_text())
        data = [
            {"key": c["key"], "shift": s, "method": m}
            for c in cases
            for s in audit.cr.HELD
            for m in audit.ARMS
        ]
        pre = pd.DataFrame(data)
        d = pd.DataFrame(
            [
                dict(
                    **a,
                    tick=i * 16,
                    audio_encode=1,
                    state_prepare=1,
                    readback_and_history=1,
                    denoise=450,
                    video_decode=v,
                    outside=1,
                    ms=454 + v,
                    peak=101,
                    allocated=92,
                )
                for a in data
                for i in range(10)
                for v in [
                    90 if i == 0 else 120 if a["method"] == audit.ARMS[0] else 110
                ]
            ]
        )
        exp = {
            "decode_proof": pre.assign(
                same_frames=True, same_latent=True, same_crop=True
            ),
            "decode_setup": pre.assign(
                automatic=True, collect_ms=2, freeze_ms=3, objects=5
            ),
            "decode_timing": d,
            "decode_meta": pd.DataFrame(
                [
                    {
                        "initial": 33,
                        "early": 128,
                        "late": 161,
                        "build_ms": 849,
                        "silent_pairs": 0,
                        "allocated": 101,
                        "reserved": 120,
                    }
                ]
            ),
        }
        self.assertTrue(audit.check(exp.get)[-1])
        i = d.index[-1]
        d.loc[i, ["ms", "video_decode"]] += 100
        self.assertFalse(audit.check(exp.get)[-1])
        exp["decode_meta"].loc[0, "early"] = 127
        with self.assertRaises(ValueError):
            audit.check(exp.get)
        exp["decode_meta"].loc[0, "silent_pairs"] = 1
        self.assertFalse(audit.check(exp.get)[-1])


class ShoulderScales(unittest.TestCase):
    def test_cap_never_bridges_a_missing_tick_by_one(self):
        from phase4.shoulder_path import intervals

        for _, a, b, lag in intervals(58):
            self.assertLess(b, 58)
            self.assertNotEqual((89 + a) % 25, 24)
            self.assertNotEqual((89 + b) % 25, 24)
            self.assertEqual(b - a, lag + int((89 + a + lag) % 25 == 24))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_measure_all_arms_on_common_frames(self):
        import pandas as pd

        from phase4 import shoulder_report as test

        frames = [[a, b, lag, 7, 1.2] for _, a, b, lag in test.intervals()]
        cases = [
            {"key": k, "method": m, "samples": frames}
            for k in test.PEOPLE
            for m in test.ARMS
        ]
        cases[0]["samples"] = [[*frames[0][:3], 4, None], *frames[1:]]
        evidence = {
            "shoulder_path": test.pool(cases),
            "shoulder_shift": pd.DataFrame({"i": range(4), "value": [2, 1, 0.625, 0]}),
        }
        x = evidence["shoulder_path"]
        first = x[(x.key == test.PEOPLE[0]) & (x.lag == 1) & (x.crossing == 2)]
        self.assertTrue((first.n - first.matched).eq(1).all())
        self.assertTrue(test.check(evidence.get).within.all())
        x.loc[first.index[0], "matched"] -= 1
        with self.assertRaises(ValueError):
            test.check(evidence.get)
        cases[0]["samples"] = frames[1:]
        with self.assertRaises(ValueError):
            test.pool(cases)


class QuietForks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_fixed_schedules_keep_both_orientations_and_all_speech(self):
        import pandas as pd

        from phase4.switch_report import schedules

        frames = []
        trials = []
        for job in ("a", "b"):
            for branch in (1, 0):
                k = {"job": job, "key": "new", "branch": branch}
                frames.append({**k, "seam": 10.0, "bytes": 1000})
                for panel in ("original", "reflected"):
                    for event in (-1, 0):
                        obs = 240 if event == -1 else 160 * (1 - branch)
                        miss = int(
                            event == 0
                            and job == "a"
                            and panel == "reflected"
                            and branch
                        )
                        trials.append(
                            {
                                **k,
                                "panel": panel,
                                "event": event,
                                "long": obs,
                                "above": obs,
                                "active": 4,
                                "last": miss,
                                "first": 2,
                                "lost": 0,
                            }
                        )
        e = pd.DataFrame(trials)
        v = pd.DataFrame(frames)
        _, report = schedules(e, v)
        self.assertAlmostEqual(report.loc[1, "worst_reduction"], 0.4)
        self.assertEqual(report.loc[1, "ending_per_view"], 1)
        self.assertFalse(report.necessary.any())
        self.assertTrue(schedules(e.assign(last=0), v)[1].loc[1, "necessary"])
        with self.assertRaises(ValueError):
            schedules(e, v.assign(seam=0))

    def test_fork_starts_at_first_unseen_opportunity(self):
        from phase4.attribution import AT, prefix, route

        self.assertEqual(AT, (176, 496, 656))
        self.assertEqual(sum(1 + prefix(i) for i in range(24)), 77)
        for choice in range(8):
            on = []
            for i in range(24):
                parent, fired = route(i, choice & prefix(i))
                self.assertEqual(parent, choice & prefix(i - 1) if i else 0)
                if fired:
                    on.append(32 * i + 16)
            self.assertEqual(on, [t for k, t in enumerate(AT) if choice & (1 << k)])
        with self.assertRaises(ValueError):
            route(14, 2)
        with self.assertRaises(ValueError):
            prefix(-1)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_interaction_is_shared_between_past_and_present(self):
        from phase4 import switch_report as test

        # Responds 40 ms now and 80 ms to earlier prompts with an extra 200 ms jointly.
        v = [400, 400, 400, 320, 360, 360, 360, 80]
        self.assertEqual(test.attribution(v, 2), (140, 180, [40, 40, 40, 240]))
        self.assertEqual(test.attribution(v, 0), (0, 0, [0]))
        with self.assertRaises(ValueError):
            test.attribution(v, -1)
        x = np.zeros(768)
        x[189:195] = 0.1
        x[508:511] = 0.09
        x[499] = np.nan
        mark = test.segments(x)
        self.assertEqual([p["lost"] for p in mark], [0, 0, 1, 0])
        self.assertGreater(mark[1]["long"], 0)
        self.assertEqual(mark[2]["long"], 0)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_each_coded_pair_is_selected_by_the_available_prefix(self):
        from unittest.mock import patch

        from phase4 import switch_report as test

        def packet(i, b):
            row = {"i": i, "branch": b, "key": "trial", "bytes": 100 + b}
            return {**row, **{k: [float(b)] * 64 for k in ("light", *test.rr.PANELS)}}

        data = [
            packet(i, b) for i in range(0, 24, 2) for b in range(test.prefix(i + 1) + 1)
        ]
        with patch.object(test, "PEOPLE", ("trial",)):
            records = list(test.assemble(data[::-1]))
            self.assertEqual(len(records), 8)
            _, _, size, full = records[6]
            np.testing.assert_array_equal(
                full["trace"][::64], [0] * 7 + [2] * 3 + [6] * 2
            )
            self.assertEqual(size, 1218)
            for invalid in (data[:-1], data + [data[0]]):
                with self.assertRaises(ValueError):
                    list(test.assemble(invalid))


class SizedControl(unittest.TestCase):
    def test_nested_clocks_and_late_onset(self):
        from dataclasses import dataclass

        from phase4.prompt_length import choose

        @dataclass(frozen=True)
        class Cue:
            speech_chunks: int
            profile: str
            epoch: int = 3

        voice = np.full(15 * 1920, 8, np.int16)
        late = np.zeros_like(voice)
        late[-1] = -32768
        quiet = np.zeros_like(late)
        prior = Cue(5, "speaking", 2)
        for i in range(5):
            prior = choose("qdouble", Cue(i + 1, "onset"), prior, voice, 3, (i % 4) * 8)
            self.assertEqual(prior.profile, "onset" if i < 4 else "speaking")
        self.assertEqual(
            choose("qdouble", Cue(0, "quiet"), prior, late, 3, 8).speech_chunks, 0
        )
        first = choose("qgroup", Cue(0, "quiet"), None, late, 3, 0)
        self.assertEqual(first, Cue(1, "onset"))
        second = choose("qgroup", Cue(2, "speaking"), first, voice, 3, 8)
        self.assertEqual(second, first)
        self.assertEqual(choose("qgroup", Cue(1, "onset"), None, voice, 3, 24), first)
        self.assertEqual(
            choose("qgroup", Cue(0, "quiet"), first, quiet, 3, 16).profile, "quiet"
        )
        with self.assertRaises(ValueError):
            choose("qgroup", Cue(2, "onset"), first, quiet, 3, 16)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_compare_prompt_log_with_counter_and_input_image(self):
        import pandas as pd

        from phase4.provisional_report import audit_cues

        cues = pd.DataFrame(
            [
                ("a", 1, m, 8 * i, b, c, n)
                for m, seq in (
                    (
                        "duration8",
                        [(1, 1, 1), (1, 1, 2), (2, 1, 3), (2, 1, 4), (2, 2, 5)],
                    ),
                    (
                        "grouped8",
                        [(0, 1, 1), (1, 1, 1), (1, 1, 2), (2, 1, 2), (2, 2, 3)],
                    ),
                )
                for i, (b, c, n) in enumerate(seq)
            ],
            columns=["key", "shift", "method", "tick", "ordinary", "selected", "count"],
        )
        images = cues[cues.tick.eq(0)].copy()
        images["equal"] = images.method.eq("duration8")
        self.assertEqual(audit_cues(cues, cues, images).boosted.sum(), 8)
        with self.assertRaises(ValueError):
            audit_cues(cues.iloc[:-1], cues, images)
        cues.loc[1, "count"] = 1
        with self.assertRaises(ValueError):
            audit_cues(cues, cues, images)


class ContextEdges(unittest.TestCase):
    def test_right_edge_and_wrapping(self):
        from phase4 import quarter_input as qi

        for limits in qi.BUDGETS.values():
            qi.check_budget(limits)
        for limits in ((7, 7, 7, 8), (7, -1, 7, 7), (15, 1, 7, 7), (7, 7, 7)):
            with self.assertRaises(ValueError):
                qi.check_budget(limits)

        class Runner:
            step = 8
            look = 7

            def __init__(self):
                self.cursor = SimpleNamespace(pcm=np.zeros(0))

            def render(self, pcm):
                n = len(self.cursor.pcm) // 1920
                self.cursor.pcm = np.zeros((n + 8) % 32 * 1920)
                return n + len(pcm) // 1920

        x = Runner()
        experiment = qi.study("qmiddle")
        experiment.configure(x, "middle8")
        with self.assertRaises(ValueError):
            x.render(np.empty(16 * 1920))
        for _ in range(2):
            widths = [x.render(np.empty((8 + x.look) * 1920)) for _ in range(4)]
            self.assertEqual(widths, [15, 25, 33, 39])
        self.assertEqual(experiment.reads, [2] * 4)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_playout_bound_prices_following_packet_on_its_own_input(self):
        from phase4 import frontier
        from phase4 import quarter_budget as qb

        costs = {(8, k): 1.0 for k in range(0, 32, 8)}
        ticks = np.arange(1, 50) * 40

        # A 2-tick extension is free only with genuine spare time.
        def estimate(method):
            return frontier.earliest(ticks, costs, method, 0, 0, configs=qb.CONFIGS)

        a, b = estimate("rolling8"), estimate("middle8")
        self.assertEqual(a.earliest, b.earliest)
        self.assertEqual(b.uninterrupted - a.uninterrupted, 80)
        costs[8, 0] = 220
        self.assertEqual(
            estimate("rolling8").uninterrupted, estimate("middle8").uninterrupted
        )


@unittest.skipUnless(importlib.util.find_spec("torch"), "tensor test")
class BodyPrompt(unittest.TestCase):
    def test_pose_text_uses_only_the_chosen_active_queries(self):
        import torch

        from phase4.body_text import local_class
        from phase4.harmonic import mask

        device = "cpu"
        body = torch.tensor(mask((254, 212, 67)))
        cue = local_class()(device)
        cue.maps = body, body.flip(0)
        cue.arm = "talkBody"
        cue.select("quiet")
        saved = cue.mask.clone()
        self.assertGreater(float(saved.sum()), 5)
        cue.arm = "talkFlat"
        cue.select("quiet")
        torch.testing.assert_close(saved.sum(), cue.mask.sum())
        cue.arm = "talkAbove"
        cue.select("quiet")
        self.assertFalse((cue.mask * saved).any())
        cue.arm = "talkQuiet"
        cue.select("onset")
        self.assertFalse(cue.mask.any())
        cue.arm = "talkOnset"
        cue.select("onset")

        # A dummy readout tests the write region including excluded context.
        def original(q, k, v, heads, mask):
            return q.new_full(q.shape, v.item())

        read = cue.wrap(original, torch.ones(1), torch.ones(1))
        for n, start in ((2304, 1536), (768, 0), (384, 0)):
            q = torch.zeros(1, n, 2)
            result = read(q, torch.zeros(1), torch.zeros(1), 1)
            expected = q.clone()
            expected[:, start : start + 384] = saved.reshape(1, 384, 1)
            torch.testing.assert_close(result, expected)
        cue.select("speaking")
        self.assertFalse(cue.mask.any())


class TemporalFeatureControl(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_portrait_mask_is_vertical_and_fits_decoder_when_idle(self):
        from unittest.mock import patch

        import torch

        from phase4 import feature_band as fb

        exp = fb.BandTrial()
        exp.b = SimpleNamespace(device="cpu")
        with patch("phase3.lip_attention.location", return_value=(252, 216, 63)):
            exp.load(None, "case-1-call07")
        body, above = exp.weights
        self.assertEqual(body.shape, (1, 1, 12, 16))
        self.assertEqual(float((body * above).sum()), 0.0)
        mask = fb.Filter(
            lambda _, __, x: x,
            "bandBody",
            body,
            fb.coefficients("cpu", False),
            exp.counts,
        )
        x = torch.randn(1, 6, 33, 36, 48)
        y = mask(None, (), x)
        torch.testing.assert_close(x[:, :, :, :18], y[:, :, :, :18])
        self.assertFalse(torch.equal(x, y))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_silent_full_decode_commits_only_the_returned_half(self):
        from collections import Counter

        import torch

        from phase4 import feature_band as fb

        def make_filter():
            return fb.Filter(
                lambda _, __, x: x,
                "bandBody",
                torch.ones(4, 6),
                fb.coefficients("cpu", False),
                Counter(),
            )

        rng = torch.Generator().manual_seed(932)
        x = torch.randn(1, 4, 33, 4, 6, generator=rng)
        full, short = make_filter(), make_filter()
        y = full(None, (), x)
        torch.testing.assert_close(y[:, :, :18], short(None, (), x[:, :, :18]))
        torch.testing.assert_close(y[:, :, 18:], x[:, :, 18:])
        future = x.clone()
        future[:, :, 17:] += torch.randn(1, 4, 16, 4, 6, generator=rng) * 20
        different = make_filter()
        torch.testing.assert_close(different(None, (), future)[:, :, :17], y[:, :, :17])
        z = torch.randn(1, 4, 17, 4, 6, generator=rng)
        after = full(None, (), z)
        for other in (short, different):
            torch.testing.assert_close(after, other(None, (), z))

    def test_matrix_is_one_sided_and_rejects_a_constant(self):
        from phase4.feature_band import matrix

        for n in (16, 17):
            for raw in (False, True):
                m = matrix(n, raw)
                np.testing.assert_allclose(m[1:].sum(axis=1), 0, atol=2e-7)
                self.assertAlmostEqual(m[0].sum(), 1.0, 6)
                self.assertEqual(np.count_nonzero(np.triu(m[1:], 4)), 0)
                if n == 17:
                    self.assertEqual(m[0, -1], 0)
                    np.testing.assert_array_equal(m[:-1, :-1], matrix(16, raw))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_controlled_motion(self):
        from phase4.feature_band import calibration

        a = calibration()
        self.assertTrue(np.all((a[:3, 1] >= 1.15) & (a[:3, 1] <= 1.35)))
        self.assertLess(abs(a[:3, 2]).max(), 40)
        self.assertLess(abs(a[-1, 1] - 1), 0.02)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_stream_matches_manual_filter_and_keeps_history_owned(self):
        import torch

        from phase4 import feature_band as fb

        basis = fb.coefficients("cpu", False)
        g = torch.Generator().manual_seed(327)
        mask = torch.rand(5, 6, generator=g)
        mask[0] = 0
        x = torch.randn(1, 3, 34, 5, 6, generator=g) * 0.2
        before = x.clone()
        first, s = fb.process(x[:, :, :18], None, mask, basis[17], fb.GAIN)
        prefix = s.prefix.clone()
        short, a = fb.process(x[:, :, :17], None, mask, basis[16], fb.GAIN)
        torch.testing.assert_close(s.prefix, a.prefix)
        torch.testing.assert_close(first[:, :, :17], short)
        y, _ = fb.process(x[:, :, 16:33], s, mask, basis[16], fb.GAIN)
        torch.testing.assert_close(y[:, :, :1], short[:, :, -1:])
        observed = torch.cat([first[:, :, 1:17], y[:, :, 1:]], 2)
        slow = left = prior = x[:, :, 0]
        for i in range(1, 33):
            v = x[:, :, i]
            lp = (v + 2 * prior + left) * 0.25
            slow = fb.DECAY * slow + (1 - fb.DECAY) * lp
            r = lp - slow
            r = r - r.mean((-2, -1), keepdim=True)
            expected = v + mask * (fb.GAIN * r).clip(-fb.BOUND, fb.BOUND)
            torch.testing.assert_close(observed[:, :, i - 1], expected)
            left, prior = prior, v
        self.assertTrue(torch.equal(x, before) and torch.equal(prefix, s.prefix))
        self.assertTrue(torch.equal(observed[:, :, :, 0], x[:, :, 1:33, 0]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_static_scene_and_uniform_bias(self):
        import torch

        from phase4 import feature_band as fb

        basis = fb.coefficients("cpu", False)
        g = torch.Generator().manual_seed(412)
        mask = torch.rand(8, 6, generator=g)
        image = torch.randn(1, 2, 1, 8, 6, generator=g)
        for x in (
            image.expand(-1, -1, 17, -1, -1),
            image + torch.randn(1, 2, 17, 1, 1, generator=g),
        ):
            actual, _ = fb.process(x, None, mask, basis[16], fb.GAIN)
            torch.testing.assert_close(x, actual, rtol=0, atol=1e-6)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "optional analysis")
class MatchedRaster(unittest.TestCase):
    def sample(self):
        import json

        import pandas as pd

        from phase4 import raster_report as r

        d, t = [], []
        for job in r.JOBS:
            for c in json.loads(r.panels.CASES.read_text()):
                for shift in r.SHIFTS:
                    fields = {"job": job, "key": c["key"], "shift": shift}
                    d.append(
                        {
                            **fields,
                            "seed": c["seed"] + 51889,
                            "musiq": 65.0,
                            "distance": 1.0,
                            "lag": 0,
                            **dict.fromkeys(r.BODY, 1.0),
                            **dict.fromkeys(r.ERRORS, 0),
                            **dict.fromkeys(
                                [
                                    "first_n",
                                    "active_n",
                                    "quiet_n",
                                    "reference_n",
                                    "flow_steps",
                                ],
                                5,
                            ),
                            **dict.fromkeys(
                                ["above_ms", "head_lost", "shoulder_lost"], 0
                            ),
                        }
                    )
                    for block in range(5):
                        t.append(
                            {
                                **fields,
                                "block": block,
                                "front": 505.0 if job == r.SPLIT else 1200.0,
                                "back": 295.0 if job == r.SPLIT else 0.0,
                            }
                        )
        return {"raster_scores": pd.DataFrame(d), "raster_times": pd.DataFrame(t)}

    def test_rate_never_overrules_quality_or_deadline(self):
        from phase4 import raster_report as r

        z = self.sample()
        q = r.check(z.get)
        a = q.loc["primary", r.SPLIT]
        self.assertTrue(a.timing and a.quality)
        self.assertEqual(a.rate, 40)
        self.assertEqual((a.lo, a.hi, a.worst_leave), (40, 40, 40))
        x = z["raster_scores"]
        x.loc[x.job.eq(r.SPLIT) & x["shift"].eq(3), "active_miss"] = 1
        t = z["raster_times"]
        t.loc[t.job.eq(r.SPLIT) & t["shift"].eq(11) & t.block.eq(0), "front"] = 641.0
        q = r.check(z.get)
        self.assertTrue(q.loc[("primary", r.SPLIT), "timing"])
        self.assertFalse(q.loc[("primary", r.SPLIT), "quality"])
        self.assertFalse(q.loc[("repeat", r.SPLIT), "timing"])
        self.assertTrue(q.loc[("repeat", r.SPLIT), "quality"])

    def test_unpaired_block_and_changed_seed_are_rejected(self):
        from phase4 import raster_report as r

        for k in ("block", "seed"):
            z = self.sample()
            z["raster_scores" if k == "seed" else "raster_times"].loc[0, k] = -1
            with self.assertRaises(ValueError):
                r.check(z.get)

    def test_paper_shape_requires_explicit_opt_in(self):
        import hashlib
        import tempfile
        from pathlib import Path

        from phase3.score_iqa import verify

        v = np.zeros((2, 512, 768, 3), dtype="uint8")
        digest = hashlib.sha256(v).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.npy"
            np.save(path, v, allow_pickle=False)
            with self.assertRaises(ValueError):
                verify(path, digest)
            self.assertEqual(verify(path, digest, paper_grid=True).shape, v.shape)


@unittest.skipUnless(importlib.util.find_spec("pandas"), "optional analysis")
class WholeRecordings(unittest.TestCase):
    def test_alignment_is_nested_and_pairing_is_shared(self):
        from phase4.resampling import draws

        idx = draws(80, 8, 4, 2)
        np.testing.assert_array_equal(idx, draws(80, 8, 4, 2))
        pair = idx.reshape(80, 4, 8, 2)
        np.testing.assert_array_equal(pair[:, :, :, 0] + 1, pair[:, :, :, 1])
        self.assertTrue((pair[:, :, :, 0] % 2 == 0).all())
        self.assertTrue((np.ptp(pair[:, :, :, 0] // 16, axis=2) == 0).all())
        self.assertTrue((np.ptp(pair[:, :, :, 0] % 16, axis=1) == 0).all())

    def test_resampled_ratios_do_not_divide_by_zero(self):
        import pandas as pd

        from phase4.resampling import draws, paired

        ref = pd.DataFrame(
            {
                "ms": [4.0, 4.0],
                "duration80": [1, 2],
                "active_miss": [0, 2],
                "lag_ms": [40, 0],
                "technical": [1.0, 1.0],
                "head": [2.0, 3.0],
                "torso": [5.0, 3.0],
                "reference_n": [50, 50],
            }
        )
        x = ref.assign(
            torso=ref.torso * 2, ms=ref.ms - 1, active_miss=ref.active_miss + 1
        )
        ix = np.vstack([np.arange(2), draws(10, 2, 1, 1)])
        r = paired(ref, x, ix)
        self.assertTrue(r.loc["torso"].eq(2).all())
        self.assertTrue(r.loc["active_pp"].eq(2).all())
        self.assertTrue(r.loc["render_ms"].eq(-1).all())
        with self.assertRaises(ValueError):
            paired(ref, x.iloc[::-1], ix)


class ExtraContext(unittest.TestCase):
    def test_only_front_edges_move(self):
        from phase4.efficiency import shifts
        from phase4.isolate import EXTRA, RealTail
        from phase4.studies import ARMS, BUDGET, DURATION, QUARTER

        class Receiver:
            look = 7
            step = 16
            appearance = exposure = weights = True

            def __init__(self):
                self.cursor = SimpleNamespace(pcm=np.zeros(0, dtype=np.int16))

            def render(self, pcm):
                self.cursor.pcm = (
                    pcm[: 16 * 1920] if not len(self.cursor.pcm) else pcm[:0]
                )
                return len(pcm) // 1920

        study = RealTail()
        self.assertEqual(tuple(EXTRA), ARMS["bodydose"])
        for name in (
            "bodydose",
            "bodyband",
            "bodytext",
            "bodykeys",
            *QUARTER,
            *DURATION,
            *BUDGET,
        ):
            self.assertEqual(shifts(name), shifts("bodyfill"))
        for arm, n in EXTRA.items():
            runner = Receiver()
            study.configure(runner, arm)
            waveform = np.arange((23 + n) * 1920, dtype=np.int16)
            with self.assertRaises(ValueError):
                runner.render(waveform[:-1])
            self.assertEqual(runner.render(waveform), 23 + n)
            np.testing.assert_array_equal(runner.cursor.pcm, waveform[: 16 * 1920])
            self.assertEqual(runner.look, 7)
            self.assertEqual(runner.render(waveform[: 23 * 1920]), 23)
            self.assertEqual(runner.look, 7 + n)
            self.assertEqual(sum(study.verify()[arm].values()), 2)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_future_handoff_never_contributes_to_immediate_count(self):
        from phase4.slack import reach

        a = 40 * np.arange(1, 81)
        self.assertEqual(reach(a, 0, 920, 3000), 0)
        self.assertEqual(reach(a, 0, 920, 3000, oracle=True), 16)
        self.assertEqual(reach(a, 32, 2200, 320, oracle=True), 4)
        self.assertEqual(reach(a, 32, 2240, 20, -1), 0)
        self.assertEqual(reach(a, 32, 2240, 20), 1)
        self.assertEqual(reach(a[:56], 32, 2240, 500, oracle=True), 1)


class UninterruptedClock(unittest.TestCase):
    def test_absolute_schedule_and_exact_circular_source(self):
        from phase4.sustain import LOOP, TICKS, due, tile

        self.assertEqual(due(1, 670), 0)
        self.assertEqual(due(2, 860), 420)
        with self.assertRaises(ValueError):
            due(128, 0)
        x = np.arange(LOOP * 3, dtype=np.int16)
        actual = tile(x, 2)
        self.assertEqual(len(actual), (TICKS + 7) * 2)
        np.testing.assert_array_equal(actual[: LOOP * 2], actual[LOOP * 2 : LOOP * 4])
        np.testing.assert_array_equal(actual[: 160 * 2], x[: 160 * 2])
        with self.assertRaises(ValueError):
            tile(x[:LOOP], 2)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_clock_slip_counts_and_thermal_stop_never_produces_rate(self):
        import pandas as pd

        from phase4.sustain_report import summarize

        r = SimpleNamespace(
            job="paced512",
            width=512,
            height=384,
            sw=0,
            hw=0,
            prime=25,
            peak=16,
            n=128,
            match=True,
        )
        start = np.arange(128) * 640
        d = pd.DataFrame(
            {
                "start": start,
                "end": start + 500,
                "tick": np.arange(128) * 16,
                "service": 499,
            }
        )
        self.assertTrue(summarize(r, d)["passes"])
        d.loc[127, ["start", "end"]] += 150
        self.assertEqual(summarize(r, d)["late"], 1)
        self.assertFalse(summarize(r, d)["passes"])
        r.n = 64
        with self.assertRaises(ValueError):
            summarize(r, d.iloc[:64])
        r.hw = 20
        result = summarize(r, d.iloc[:64])
        self.assertFalse(result["passes"])
        self.assertTrue(np.isnan(result["rate"]))
        r.n, r.hw, r.match = 128, 0, False
        d.loc[127, ["start", "end"]] -= 150
        self.assertFalse(summarize(r, d)["passes"])


@unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
class BriefPlayback(unittest.TestCase):
    def test_marked_pairs_require_same_audio_and_known_bounds(self):
        import pandas as pd

        from phase4.brief import playback

        d = pd.MultiIndex.from_product(
            [["math", "answer", "search"], range(16), ["joint7", "calm7"]],
            names=["case", "phase", "mode"],
        ).to_frame(index=False)
        d["exact"] = True
        d["delay"] = 3400 - 80 * ((d.phase == 0) & (d["mode"] == "calm7"))
        d["answer_low"] = (d.delay + 700).where(d.case != "search")
        d["answer_high"] = d.answer_low + 120
        audio, a, b = playback(d.sample(frac=1, random_state=1))
        self.assertEqual(
            (audio.gain.sum(), a.gain.sum(), b.gain.sum()), (240, 160, 160)
        )
        for i, field, value in [
            (0, "exact", False),
            (1, "answer_high", 5000),
            (93, "answer_low", 3800),
        ]:
            trial = d.copy()
            trial.loc[i, field] = value
            with self.assertRaises(ValueError):
                playback(trial)
        with self.assertRaises(ValueError):
            playback(d.iloc[:-1])


class RepeatBoundary(unittest.TestCase):
    def test_restore_selects_the_checkpoint_budget(self):
        from phase4 import quarter_input as qi

        class Runner:
            step = 8
            look = 7
            cursor = SimpleNamespace(pcm=np.zeros(0))

            def render(self, pcm, *, stop=False):
                if stop:
                    self.restore(self.cursor)
                    raise InterruptedError
                n = len(self.cursor.pcm) // 1920
                self.cursor = SimpleNamespace(pcm=np.zeros((n + 8) % 32 * 1920))

            def restore(self, checkpoint):
                self.cursor = checkpoint

        r = Runner()
        trial = qi.study("qagain")
        trial.configure(r, "startMore")
        front = r.cursor
        full = np.empty(19 * 1920)
        short = np.empty(15 * 1920)
        r.render(full)
        after = r.cursor
        for _ in range(3):
            r.render(short)
        self.assertEqual(r.look, 11)
        r.restore(after)
        self.assertEqual(r.look, 7)
        with self.assertRaises(InterruptedError):
            r.render(short, stop=True)
        self.assertIs(after, r.cursor)
        with self.assertRaises(ValueError):
            r.render(full)
        r.restore(front)
        self.assertEqual(r.look, 11)
        r.render(full)
        self.assertEqual(trial.reads, [2, 1, 1, 1])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_complete_repeat_does_not_assume_five_full_blocks(self):
        import pandas as pd

        from phase4 import quarter_budget as qb

        durations = {2: 128, 10: 160, 19: 160, 30: 160}
        frame = pd.DataFrame(
            [
                {"key": k, "method": m, "shift": j, "tick": i, "ms": 200}
                for k in range(8)
                for j, n in durations.items()
                for m, step in (("joint", 16), ("startMore", 8))
                for i in range(0, n, step)
            ]
        )

        def measures(data):
            return qb.services(data, ("joint", "startMore"), repeat=True)

        out = measures(frame)
        self.assertEqual(len(out), 152 * 6)
        with self.assertRaises(ValueError):
            measures(frame.iloc[1:])
        frame.loc[0, "tick"] = 128
        with self.assertRaises(ValueError):
            measures(frame)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "numeric evidence")
    def test_repeated_endings_hold_reference_fixed_across_cutoffs(self):
        import pandas as pd

        from phase4 import provisional_report as pr

        counts = pd.DataFrame(
            [
                (k, s, cut, 5, i, i + 1, i)
                for k in pr.CASES
                for s in pr.OFF_GRID
                for i, cut in enumerate(pr.episodes.CUTS)
            ],
            columns=[*pr.BY, "threshold", "active", "joint", "startMore", "both"],
        )
        original = (
            counts[counts.threshold == pr.TH]
            .melt(
                id_vars=[*pr.BY, "threshold", "active"],
                value_vars=["joint", "startMore"],
                var_name="method",
                value_name="suppressed",
            )
            .rename(columns={"active": "active_n"})
        )
        self.assertEqual(pr.check_endings(counts, original).loc[pr.TH, "active"], 160)
        for idx, key, value in [
            (1, "active", 6),
            (1, "both", 2),
            (3, "joint", 1),
            (2, "startMore", 4),
        ]:
            bad = counts.copy()
            bad.loc[idx, key] = value
            with self.assertRaises(ValueError):
                pr.check_endings(bad, original)
        with self.assertRaises(ValueError):
            pr.check_endings(counts.iloc[:-1], original)
