"""Offline invariants. Synthetic inputs only, no model imports or media."""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from phase45.follow_cheeks import ARMS, green, ycc
from phase45.follow_clock import STAGES
from phase45.follow_color import cover
from phase45.follow_edges import paired_jumps, profile, steps
from phase45.follow_effect import branch
from phase45.follow_factor import variation
from phase45.follow_parts import separate
from phase45.follow_patches import align
from phase45.follow_regions import measures
from phase45.follow_review import PANELS, schedule, summarize
from phase45.follow_runlog import check
from phase45.follow_size import PCM, SEEDS, verify
from phase45.follow_source import partition
from phase45.follow_tint import controls, duration, stats
from phase45.follow_tracks import closure, eyes, match_body, openings
from phase45.follow_upscale import lag
from phase45.follow_view import data, timing


class SilentInterval(unittest.TestCase):
    def test_must_complete_opening(self):
        self.assertEqual(openings([0.09] * 48), 0)
        self.assertEqual(openings([0.08] * 4 + [0.09] * 3), 0)
        self.assertEqual(openings([0.08] * 4 + [0.09] * 24 + [0.07] * 4 + [0.2] * 4), 2)
        self.assertEqual(closure([0.2] * 5 + [0.08] * 3), -1)
        self.assertEqual(closure([0.2] * 5 + [0.08] * 4), 200)
        self.assertEqual(closure([0.08] * 4), 0)
        with self.assertRaises(ValueError):
            openings([0.04, np.nan])

    def test_lid_windows_are_half_open(self):
        rate = np.r_[np.full(9, 0.5), 0.65, np.full(10, 0.5), 0.7]
        self.assertEqual(eyes(rate), [(10, 20)])

    def test_body_denominator(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            folder = root / "body01"
            folder.mkdir()
            table = pd.DataFrame(
                [["x", "raw", 95, 93], ["x", "display", 92, 81]],
                columns=["name", "clock", "n", "valid"],
            )
            main = pd.DataFrame(
                [["x", 0, "split", "call08", 12, 0, 1]],
                columns=["name", "mirror", "arm", "portrait", "seed", "past", "future"],
            )
            table.to_csv(folder / "body.csv", index=False)
            np.testing.assert_allclose(match_body(root, main).coverage, [1, 0.9])
            table.iloc[:1].to_csv(folder / "body.csv", index=False)
            with self.assertRaises(ValueError):
                match_body(root, main)

    def test_component_grid(self):
        i, j, k = np.indices((4, 4, 4), dtype=float) - 1.5
        q = variation(2 * i[:, :, 0] + j[:, :, 0])
        self.assertAlmostEqual(q["state_share"], 0.8)
        p = partition(i + 2 * j + 3 * k)
        self.assertAlmostEqual(p["draw"], 9 / 14)
        self.assertAlmostEqual(p["recent"], 4 / 14)
        self.assertAlmostEqual(partition(i * j * k)["anchor_recent_draw"], 1)
        self.assertIsNone(partition(i * 0)["recent"])
        with self.assertRaises(ValueError):
            partition(i[:3])


class Array(np.ndarray):
    """Small stand-in for the numeric interface of a visual tensor."""

    def float(self):
        return self.astype(np.float32)

    def to(self, dtype):
        return self.astype(dtype)

    def mean(self, *args, keepdim=False, **kw):
        return super().mean(*args, keepdims=keepdim, **kw)


class Color(unittest.TestCase):
    def test_luma_profile_uses_actual_predecessor(self):
        t = np.arange(128)
        y = np.zeros(128)
        y[31] = 8
        y[32:40] = 10
        y[40:64] = 9
        y[64:96] = np.nan
        row = profile(t, y)
        self.assertEqual((row["blocks"], row["brighter"]), (1, 1))
        self.assertEqual((row["p0"], row["p31"], row["early_minus_late"]), (2, 1, 1))
        with self.assertRaisesRegex(ValueError, "Missing full blocks"):
            profile(np.delete(t, 48), np.delete(y, 48))

    def test_exposure_recovery(self):
        t = np.arange(96)
        y = np.zeros(96)
        y[16] = 0.02
        y[32] = 2
        y[48:51] = -1
        y[64:] = 2
        half, edge = paired_jumps(t, y)
        self.assertEqual((half["eligible"], half["back1"], half["back3"]), (1, 0, 1))
        self.assertEqual((edge["matched"], edge["positive"], edge["back1"]), (2, 2, 1))
        self.assertEqual(edge["back7"], 1)
        y[61] = np.nan
        half, edge = paired_jumps(t, y)
        self.assertEqual((half["matched"], half["eligible"], edge["back7"]), (1, 0, 1))
        with self.assertRaisesRegex(ValueError, "No matched"):
            list(paired_jumps(np.delete(t, 21), np.delete(y, 21)))

    def test_luma_skips_and_gaps(self):
        # At tick 10 the 24 Hz display skips a source tick.
        ticks = np.array([9, 10, 11, 36, 37, 38, 39])
        values = np.array([1, 88, 7, 4, np.nan, 1, 2])
        ids, changes = steps(ticks, values, "display")
        self.assertEqual(dict(zip(ids, changes, strict=True)), {10: 3, 11: 3, 7: 1})
        raw, delta = steps(ticks, values)
        self.assertEqual(dict(zip(raw, delta, strict=True)), {10: 87, 11: 81, 7: 1})
        with self.assertRaises(ValueError):
            steps(ticks[::-1], values)

    def test_green_and_luminance(self):
        # Unsigned subtraction can flag red and near-neutral pixels by mistake.
        pixels = np.asarray(
            [[96, 192, 0], [210, 192, 0], [10, 191, 0], [97, 192, 0]], dtype=np.uint8
        )
        np.testing.assert_array_equal(green(pixels), [True, False, False, False])
        np.testing.assert_allclose(ycc(np.full((12, 3), 169)), [169, 0, 0], atol=1e-7)

    def test_only_common_tracks(self):
        ticks = np.array([0, 1, 66])
        tracks = {
            k: pd.DataFrame(
                {"ok": [1, 1, 1], "y": 42, "cb": 1, "cr": 2, "green": 0, "inner": 0},
                index=ticks,
            )
            for k in ARMS
        }
        tracks["whole"].loc[1, "ok"] = 0
        tracks["trim"].loc[66, "ok"] = 0
        np.testing.assert_array_equal(align(tracks, ticks), [True, False, False])
        tracks["trim"].loc[0, "green"] = np.nan
        with self.assertRaises(ValueError):
            align(tracks, ticks)
        with self.assertRaises(ValueError):
            align(tracks, ticks + 1)

    def test_subspaces(self):
        rng = np.random.default_rng(17)
        x, y = rng.normal(size=(2, 1, 128, 4, 12, 16)).astype(np.float32).view(Array)
        first = separate(x, y, "mean")
        second = separate(x, y, "spatial")
        axes = (-1, -2)
        np.testing.assert_allclose(first.mean(axes), y.mean(axes), atol=2e-7)
        np.testing.assert_allclose(second.mean(axes), x.mean(axes), atol=2e-7)
        np.testing.assert_allclose(first + second, x + y, atol=1e-6)
        with self.assertRaises(ValueError):
            separate(x, y, "unknown")

    def test_spatial_grid(self):
        q = np.full((2, 384, 512, 3), [219, 205, 22], np.uint8)
        q[1, 96:288, 128:384] = [96, 192, 150]
        values = cover(q)
        np.testing.assert_equal(values, [[0, 0], [0.25, 1]])
        for key in ("call04", "call09", "call10"):
            v = dict(measures(q, key))
            np.testing.assert_equal(
                values, np.stack([v["all"][:, 3], v["center"][:, 3]], axis=1)
            )

    def test_repeated_flags(self):
        self.assertEqual(
            duration([False, True, True, False, True]),
            {"ticks": 3, "events": 2, "longest": 2, "first": 1},
        )
        x = pd.DataFrame(
            {"clock": "raw", "area": "all", "tick": np.arange(384), "green": 0.005}
        )
        y = x.assign(area="center")
        y.loc[30:33, "green"] = 0.006
        frame = pd.concat([x, y])
        v = branch(frame)
        self.assertEqual((v["blocks"], v["ticks"], v["events"]), (2, 4, 1))
        with self.assertRaises(ValueError):
            branch(frame.iloc[:-1])

    def test_exact_comparison_ticks(self):
        trace = pd.DataFrame(
            {
                "tick": np.arange(805),
                "arm": "plain",
                "clock": "raw",
                "area": "all",
                "key": "call04",
                "folder": "a",
                "clip": "b",
                "green": 0.1,
                "y": 140.0,
                "cb": 12.0,
                "cr": 30.0,
            }
        )
        trace.loc[800:, "green"] = 0.104
        trace.loc[804, "green"] = 0.106
        check = list(stats(trace))
        self.assertEqual((check[0]["first"], check[0]["ticks"]), (804, 1))
        whole = trace.assign(arm="whole-call04")
        self.assertEqual(len(list(controls(pd.concat([trace, whole])))), 1)
        with self.assertRaises(ValueError):
            list(controls(pd.concat([trace, whole.iloc[1:]])))


class Decoder(unittest.TestCase):
    def test_pixels_may_change_but_state_and_recipe_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            plain, trim = (Path(folder) / name for name in ("plain", "trim"))
            cfg = {
                "pcm": PCM,
                "seed": SEEDS[0],
                "cool": 0.36,
                "open_rest": 0,
                "width": 512,
            }
            blocks = [
                {"portrait": f"p{i // 24}", "method": "fast", "i": i % 24, "state": [i]}
                for i in range(192)
            ]
            for path in (plain, trim):
                path.mkdir()
                (path / "guards.jsonl").write_text("{}\n")
                (path / "protocol.json").write_text(
                    json.dumps(cfg | {"trim": path == trim})
                )
                (path / "blocks.jsonl").write_text(
                    "".join(json.dumps(q | {"sha": path.name}) + "\n" for q in blocks)
                )
            self.assertEqual(verify(plain, trim, 1), 0)
            trial = trim / "protocol.json"
            original = trial.read_text()
            trial.write_text(json.dumps(cfg | {"trim": True, "width": 640}))
            with self.assertRaisesRegex(ValueError, "configuration"):
                verify(plain, trim, 1)
            trial.write_text(original)
            changed = trim / "blocks.jsonl"
            changed.write_text(
                changed.read_text().replace('"state": [127]', '"state": [126]')
            )
            with self.assertRaisesRegex(ValueError, "State drift"):
                verify(plain, trim, 1)


class Timing(unittest.TestCase):
    def test_record_includes_failed_attempts(self):
        r = {
            "job": "c1",
            "runner": "gpu",
            "allocator": "expandable",
            "start_s": 8,
            "study": "C",
            "elapsed_s": 50,
            "limit_s": 100,
            "exit": 1,
            "thermal_checked": "",
        }
        s = {
            **r,
            "job": "c2",
            "start_s": 58,
            "exit": 0,
            "thermal_checked": "zero_delta",
        }
        self.assertEqual(check([r, s])["C"], 100)
        for change in [
            {"start_s": 57},
            {"limit_s": 2651},
            {"thermal_checked": ""},
            {"study": "F"},
        ]:
            with self.assertRaises(ValueError):
                check([r, s | change])

    def test_lag_control(self):
        x = np.random.default_rng(19).normal(size=180)
        self.assertEqual([lag(np.roll(x, 3), x, d)[0] for d in (-2, 0, 2)], [5, 3, 1])
        self.assertEqual(lag(x, x * 0, 0), (None, None))

    def test_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            x = pd.DataFrame(
                {
                    "phase": np.arange(24),
                    "name": "answer",
                    "mode": "base7",
                    "job": "voiceslot",
                    "annotated_lo": np.nan,
                    "annotated_hi": np.nan,
                    "delay_ms": 8.0,
                    **dict.fromkeys(STAGES, 1.0),
                }
            )
            x.to_csv(out / "local_clock.csv", index=False)
            pd.DataFrame(
                [{"wins": 1, "n": 96, "extra_ms": 0, "stress": "normal"}]
            ).to_csv(out / "slots.csv", index=False)
            self.assertEqual(timing(out)["median"], 8)
            x.loc[2, "slot"] = 12
            x.to_csv(out / "local_clock.csv", index=False)
            with self.assertRaises(ValueError):
                timing(out)
            with self.assertRaises(ValueError):
                data([np.inf])


class Panel(unittest.TestCase):
    def test_balance(self):
        q = schedule(20261220)
        self.assertEqual(len(q), 5)
        for panel in q.values():
            self.assertEqual(len({entry[:3] for entry in panel}), 32)
            self.assertTrue(all(a[0] != b[0] for a, b in pairwise(panel)))
            self.assertEqual(sum(t[3] for t in panel), 16)
        for item in {entry[:3] for entry in q["1"]}:
            self.assertIn(
                sum(x[3] for a in q.values() for x in a if x[:3] == item), (2, 3)
            )

    def test_votes_and_tags_follow_method_after_swap(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            tests = []
            key = {}
            for panel, records in schedule(3).items():
                votes = []
                table = []
                for i, (person, t, p, rev) in enumerate(records):
                    fields = {"A": PANELS[p + rev], "B": PANELS[p + 1 - rev]}
                    table.append(
                        dict(portrait=person, window=t, pair=p, sha256=str(i), **fields)
                    )
                    label = "B" if rev else "A"
                    value = {"choice": label, "sha256": str(i), "A": [], "B": []}
                    if panel != "1":
                        value[label] = ["eyes"]
                    votes.append(value)
                key[panel] = table
                path = root / (panel + ".json")
                path.write_text(json.dumps({"panel": panel, "votes": votes}))
                tests.append(path)
            (root / "private-key.json").write_text(json.dumps(key))
            with self.assertRaises(ValueError):
                summarize(root, [tests[0], tests[0]])
            summarize(root, tests[:1])
            self.assertFalse((root / "consensus.csv").exists())
            summarize(root, tests)
            with (root / "consensus.csv").open(newline="") as f:
                out = list(csv.DictReader(f))
            self.assertEqual(len(out), 32)
            for row in out:
                arm = PANELS[int(row["pair"])]
                self.assertEqual(row["prefer_" + arm], "5")
                self.assertEqual(row[arm + "_eyes"], "4")
                self.assertIn(arm + "_eyes", row["inspect"])
