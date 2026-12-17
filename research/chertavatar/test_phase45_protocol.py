"""No model weights required for these paired and timing checks."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from phase45.arrival import Arrivals
from phase45.inbox import Inbox, Receipt, filter_side
from phase45.inbox import attach as tap_receipts
from phase45.intervals import bootstrap, exact, read, write
from phase45.local_av import clock as playout
from phase45.motion import residual
from phase45.sender import Progress, attach
from phase45.sequence import FS
from phase45.stability import excursions, series


class MixedVoice(unittest.TestCase):
    def test_full_factorial(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Requires analysis dependencies")
        from phase45 import confirmation as c
        from phase45.design import TRANSFER
        from phase45.edges import edge

        track = np.sin(np.arange(100) * 0.38) * 0.055 + 0.08
        points = []
        for i, offset in enumerate((37, 206, 379, 595)):
            for theta in (0.065, 0.08, 0.095):
                a = edge(track, track, 29, 50, 42, offset, theta)
                for key in TRANSFER:
                    for flip in (0, 1):
                        for arm in ("ref", "subject"):
                            points.append(
                                dict(
                                    key=key,
                                    arm=arm,
                                    recording=i + 1,
                                    offset=offset,
                                    mirror=flip,
                                    threshold=theta,
                                    **a,
                                )
                            )
        with TemporaryDirectory() as name:
            d = Path(name)
            (d / "complete.json").write_text(
                json.dumps({"rows": len(points), "tracks": len(points) // 12})
            )
            y = pd.DataFrame(points)
            y.to_csv(d / "edges.csv", index=False)
            f = c.load(d.parent, d.name)
            g = [t for t in c.speech(f) if t["threshold"] == 0.08]
            self.assertEqual(len(g), 4)
            self.assertTrue(all(t["scenes"] == 32 and t["active_miss"] == 0 for t in g))
            self.assertEqual(len(list(c.by_recording(f))), 8)
            p = list(c.paired(f, [("control", None, "ref", "subject", TRANSFER)]))
            self.assertTrue(all(t["paired"] == 0 for t in p))
            for col, value in [
                ("mirror", 2),
                ("recording", 0),
                ("offset", 38),
                ("active_miss", 123),
                ("quiet_usable_ms", -1),
            ]:
                z = y.copy()
                z.loc[0, col] = value
                z.to_csv(d / "edges.csv", index=False)
                with self.assertRaises(ValueError):
                    c.load(d.parent, d.name)


class Evidence(unittest.TestCase):
    def test_pairs(self):
        data = [
            {
                "job": "job",
                "key": k,
                "i": i,
                "control": "native",
                "trial": "whole",
                "steps": 4,
                "seed": 2,
                "rgb": 1,
                "cue": 1,
                "latent": 1,
                "state": 1,
                "a_ms": 2 * (301 + i),
                "b_ms": 301 + i,
            }
            for k in ["left", "right", "third", "fourth"]
            for i in range(4)
        ]
        with TemporaryDirectory() as directory:
            file = Path(directory) / "pairs.csv"
            write(file, data)
            (row,) = exact(read(file))
            with self.assertRaises(FileExistsError):
                write(file, data)
        self.assertEqual(row["paired_gain"], 2)
        self.assertEqual(row["state"], 16)
        for bad in [
            data[1:],
            [*data[1:], data[1]],
            [*data[1:], dict(data[0], a_ms=-1)],
            [*data[1:], dict(data[0], seed=3)],
        ]:
            with self.assertRaises(ValueError):
                list(exact(bad))
        data[-1]["state"] = 0
        self.assertEqual(next(exact(data))["state"], 15)

    def test_clusters(self):
        est, low, high = bootstrap([[2], [-2]])
        self.assertEqual(est[0], 0)
        self.assertEqual((low, high), ([None], [None]))
        x = np.arange(24).reshape(8, 3)
        est, low, high = bootstrap(x)
        np.testing.assert_equal(est, np.median(x, axis=0))
        np.testing.assert_equal(np.diff(low), np.ones(2))
        np.testing.assert_equal(np.diff(high), np.ones(2))
        for bad in [[[3]], [[np.nan, 4], [1, 1]], [2, 3]]:
            with self.assertRaises(ValueError):
                bootstrap(bad)


class Display(unittest.TestCase):
    def test_untouched_prefix(self):
        u = np.random.default_rng(213).normal(size=(8, 3, 5, 4))
        y = u.copy()
        y[6:] += 8.75
        for kind in ["past", "trend", "pair", "joint", "blend"]:
            np.testing.assert_allclose(residual(u[:6], kind), residual(y, kind)[:6])
            np.testing.assert_array_equal(residual(np.ones_like(u), kind), 0)
        np.testing.assert_allclose(
            residual(u, "pair").reshape(4, 2, -1).sum(1), 0, atol=1e-14
        )
        for bad in (u[:2], u[1:]):
            with self.assertRaises(ValueError):
                residual(bad, "pair")


class LongMovie(unittest.TestCase):
    def test_failed_middle_without_failed_ending(self):
        x = np.ones(2000) * 110
        x[997:1020] = 1
        x[1279:1300] = 0
        x[1298:1302] = 46
        m = excursions(x)
        self.assertEqual(m["black_max_ticks"], 23)
        self.assertEqual(m["black_ticks"], 42)
        self.assertEqual(m["dark_ticks"], 46)
        self.assertEqual(m["dark_first"], 997)
        self.assertEqual(m["jump_ticks"], 5)
        self.assertEqual(m["min"], 0)
        for bad in (np.zeros(1000), x + np.nan, x[:720]):
            with self.assertRaises(ValueError):
                excursions(bad)

    def test_same_phases(self):
        def sample(i, j, extra=0):
            t = {
                d: 1 + i // 25 + extra
                for d in (
                    "photo",
                    "warm",
                    "detail",
                    "luma",
                    "cx",
                    "cy",
                    "left",
                    "right",
                    "size",
                    "gape",
                    "iris",
                    "yaw",
                )
            }
            return dict(t, job="j", key="p", i=i, j=j, t=(32 * i + j + 1) / 25, ok=1)

        data = [sample(i, j) for i in range(1407) for j in range(2, 32, 8)]
        data.extend(sample(110, j, 500) for j in (1, 3, 4, 5))
        cycles = list(series("j", data))
        self.assertEqual(len(cycles), 56)
        self.assertEqual(cycles[4]["photo"], 5)
        self.assertEqual(cycles[4]["d_photo"], 4)
        for invalid in (data[1:], data + [data[3]]):
            with self.assertRaises(ValueError):
                list(series("j", invalid))


class Ledger(unittest.IsolatedAsyncioTestCase):
    def data(self):
        p = np.arange(23 * FS, dtype=np.int16)
        a = SimpleNamespace(
            pcm=p[: 16 * FS].copy(),
            lookahead=p[:0],
            epoch=9,
            response_id="x",
            sample_start=89 * FS,
        )
        s = SimpleNamespace(epoch=9, response_id="x", position=0, samples=p)
        return a, s

    def test_causal_receipts(self):
        audio, source = self.data()
        box = Inbox(audio, 0)
        offer = Receipt(box, 0)
        track = source.samples.copy()
        source.samples = track[: 19 * FS + 7].copy()
        box.observe(source)
        self.assertFalse(offer.offer(0, 0))
        self.assertTrue(offer.offer(1, 72))
        self.assertEqual(offer.got, 3)
        source.samples.fill(0)
        np.testing.assert_array_equal(offer.packet(), track[: 19 * FS])
        source.samples = track
        box.observe(source)
        self.assertTrue(offer.offer(2, 150))
        self.assertFalse(offer.offer(3, 240))
        self.assertEqual([0, 3, 7, 7], offer.offsets)
        self.assertTrue(all(z is None or z >= 0 for z in offer.seen))
        self.assertEqual(source.position, 0)
        np.testing.assert_array_equal(offer.packet(), track)

    def test_expired_before_update(self):
        a, s = self.data()
        for k, u in [("epoch", 10), ("response_id", "y"), ("position", 1)]:
            box = Inbox(a, 0)
            box.observe(SimpleNamespace(**{**vars(s), k: u}))
            self.assertTrue(box.expired)
            box.observe(s)
            self.assertEqual(box.pushed, 0)
        s.samples[0] += 2
        with self.assertRaises(ValueError):
            Inbox(a, 0).observe(s)

    async def test_resampling_margin_after_render(self):
        from collections import Counter
        from dataclasses import make_dataclass

        a, s = self.data()
        Media = make_dataclass("Media", list(vars(a)))
        Batch = make_dataclass("Batch", ["audio"])
        original = Media(**vars(a))
        table = Counter()
        packet = s.samples.copy()
        s.receiving = True
        s.samples = packet[: 16 * FS]

        async def send(x, expire):
            self.assertIs(x, original)
            self.assertEqual(x.lookahead.size, 0)
            if expire:
                s.epoch += 1
            s.samples = packet
            return (Batch(x),)

        w = SimpleNamespace(buffer=s, render=send)
        runner = SimpleNamespace(worker=w, stats=table)
        filter_side(runner, 24)
        (out,) = await w.render(original, False)
        np.testing.assert_array_equal(
            out.audio.lookahead, packet[16 * FS : 16 * FS + 24]
        )
        self.assertEqual(table, Counter(ready_filter=1))
        (late,) = await w.render(original, True)
        self.assertIs(late.audio, original)
        self.assertIs(out.audio.pcm, original.pcm)
        self.assertEqual(s.position, 0)

    async def test_exception_clears_owner(self):
        a, s = self.data()
        owner = SimpleNamespace(live=None)

        async def fail(x):
            self.assertIsNotNone(owner.live)
            raise RuntimeError("abort")

        w = SimpleNamespace(buffer=s, render=fail)
        tap_receipts(SimpleNamespace(worker=w), owner)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            await w.render(a)
        self.assertIsNone(owner.live)


class FilmChecks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Requires scipy")
    def test_both_directions(self):
        from phase45.film import delay

        x = np.random.default_rng(32).standard_normal(12345) * 500
        for k in (0, -37, 23):
            y = np.roll(x, k)
            lag, corr = delay(x, y, radius=100)
            self.assertEqual(lag, k)
            self.assertGreater(corr, 0.999)
        with self.assertRaises(ValueError):
            delay(x, x * 0, radius=100)
        with self.assertRaises(ValueError):
            delay(x, x[:-345], radius=100)

    def test_decode_final_partial_chunk_and_track_origin(self):
        import shutil
        import subprocess

        from phase45.film import decode_audio, frames, probe

        if not all(shutil.which(j) for j in ("ffmpeg", "ffprobe")):
            self.skipTest("Requires FFmpeg")
        with TemporaryDirectory() as d:
            p = Path(d) / "test.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=96x64:r=25:d=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=150:sample_rate=48000:duration=1",
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    str(p),
                ],
                check=True,
                timeout=30,
            )
            offset = probe(p, 96, 64, 25)
            self.assertEqual(offset, 0)
            self.assertAlmostEqual(len(decode_audio(p, offset)) / 48000, 1, delta=0.025)
            sizes = [(k, x.shape) for k, x in frames(p, 96, 64, 25, 12)]
            self.assertEqual(
                sizes,
                [(0, (12, 64, 96, 3)), (12, (12, 64, 96, 3)), (24, (1, 64, 96, 3))],
            )
            with self.assertRaises(ValueError):
                probe(p, 96, 64, 23)
            with self.assertRaises(ValueError):
                list(frames(p, 96, 64, 26, 12))


class Transport(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pandas"), "Requires pandas")
    def test_receiver_pairing(self):
        import pandas as pd

        from phase45.receiver import paired

        t = pd.DataFrame(
            [
                {
                    "name": "math",
                    "mode": mode,
                    "phase": i,
                    "marker_ms": 3600 + i * 40,
                    "voice_ms": 500,
                    "context_slot_ms": 160 + (7 - i) * 40,
                    "compute_ms": 320,
                    "play_ms": 80,
                    "delivery_ms": hold,
                    "delay_ms": 1060 + (7 - i) * 40 + hold,
                    "annotated_lo": 1320 + (7 - i) * 40 + hold,
                    "annotated_hi": 1440 + (7 - i) * 40 + hold,
                    "cut_ms": None,
                    "input_sha": "same",
                    "inserted_ms": 0,
                    "gaps_ms": 20 if i == 1 and mode == "flow0" else 0,
                }
                for mode, hold in (("base7", 410), ("flow0", 170))
                for i in range(8)
            ]
        )
        (row,) = paired(t.sample(frac=1, random_state=1), "study")
        self.assertEqual(row["new_display_gaps"], 1)
        self.assertEqual(row["high"], -240)
        self.assertEqual(row["faster"], 8)
        with self.assertRaises(ValueError):
            list(paired(t.iloc[1:], "study"))
        with self.assertRaises(ValueError):
            list(paired(pd.concat([t, t]), "study"))
        for key, value in (("marker_ms", 1), ("input_sha", "wrong"), ("cut_ms", 10)):
            bad = t.copy()
            bad.loc[0, key] = value
            with self.assertRaises(ValueError):
                list(paired(bad, "study"))
        t.loc[0, "annotated_hi"] += 30
        with self.assertRaises(AssertionError):
            list(paired(t, "study"))

    def test_sink_holds_through_gaps(self):
        p = [[0, 25, 0, 0], [25, 16, 126, 25920]]
        y = np.arange(16 * 960, dtype=np.int16)
        ix, wave = playout(p, y)
        np.testing.assert_array_equal(ix[23:29], [23, 23, 23, 23, 25, 26])
        self.assertEqual(ix[-1], 40)
        self.assertFalse(wave[:25920].any())
        np.testing.assert_array_equal(wave[25920:], y)
        with self.assertRaises(ValueError):
            playout(p, np.pad(y, (24000, 0)))
        with self.assertRaises(ValueError):
            playout([p[0], [25, 16, 16 * 1920 + 1, 25920]], y)
        with self.assertRaises(ValueError):
            playout(p, y[:-1])
        with self.assertRaises(ValueError):
            playout([p[0], [25, 16, 99, 23999]], y)

    def test_packet_lifetime(self):
        y = np.arange(23 * FS, dtype=np.int16)
        for method, schedule in (
            ("burst0", [0, 0, 3, 6]),
            ("stall0", [0, 0, 0, 6]),
            ("flow0", [0, 2, 5, 6]),
            ("fixed0", [0] * 4),
        ):
            stream = Arrivals(method, 16, lambda n: y[: n * FS])
            for step, t in enumerate([0, 119.99, 239.99, 240]):
                stream.offer(step, t)
                packet = stream.packet()
                self.assertEqual(len(packet), (16 + schedule[step]) * FS)
                self.assertFalse(np.shares_memory(packet, y))
            self.assertEqual(stream.offsets, schedule)
        with self.assertRaises(ValueError):
            Arrivals("plain", 16, lambda n: y[:-1]).packet()

    def test_receipt_expiry(self):
        p = Progress()
        for t in range(4):
            self.assertIsNone(p.wait(1, 5, 1.2, 0.16))
            p.observe(t, 1 + 0.04 * t, False)
        self.assertAlmostEqual(p.wait(1.12, 5, 1.32, 0.16, floor="recent"), 0.04)
        self.assertIsNone(p.wait(1.25, 5, 1.32, 0.16))
        p.observe(4, 1.16, True)
        self.assertIsNone(p.wait(1.16, 4, 1.32, 0.16))
        self.assertEqual(p.valid, 0)
        self.assertEqual(len(p.receipts), 1)

    def test_fallback(self):
        for n in (0, 5):
            with self.assertRaises(ValueError):
                attach(SimpleNamespace(max_listen=n, receipt_gate=object()), 0.12, 0.16)
        r = SimpleNamespace(
            max_listen=0,
            receipt_gate=None,
            worker=SimpleNamespace(deliver=None),
            _send_wait=lambda i: None,
            sent_speech_epoch=4,
            published=0,
            earliest_play=2,
        )
        p = attach(r, 0.16, 0.16, breaker=True)
        p.completed(4, 0.16, 0.16)
        self.assertIsNone(p.blocked)
        p.completed(4, 0.161, 0.16)
        self.assertEqual(p.blocked, 4)
        item = SimpleNamespace(
            speech_samples=6,
            response_start=10,
            batch=SimpleNamespace(audio=SimpleNamespace(epoch=4, sample_start=5 * FS)),
        )
        p.wait = lambda *a, **kw: 0
        self.assertIsNone(r._send_wait(item))
        r.sent_speech_epoch = item.batch.audio.epoch = 5
        self.assertEqual(r._send_wait(item), 0)
        item.speech_samples = 0
        self.assertIsNone(r._send_wait(item))


class CleanReplay(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional torch package")
    def test_component_swap(self):
        import torch

        from phase45.perturb import mix

        x, y = (torch.arange(72).reshape(4, 6, 3).float() / 7, torch.ones(4, 6, 3))
        for k, flag, direction in ((1, "dc", "ac"), (0, "static", "diff")):
            s = mix(x, y, flag)
            torch.testing.assert_close(s.mean(k), y.mean(k))
            torch.testing.assert_close(s + mix(x, y, direction), x + y)
        u = mix(x, y, "z2")
        torch.testing.assert_close(u[2], y[2])
        torch.testing.assert_close(u[[0, 1, 3]], x[[0, 1, 3]])
        with self.assertRaises(ValueError):
            mix(x[:1], y, "one")
        with self.assertRaises(ValueError):
            mix(x, y, "random")

    def test_drop_and_calibration(self):
        from phase45.validation import COHORT, counts, playback

        self.assertEqual(len({x[0] for x in COHORT}), 10)
        x = np.full(800, 100.0)
        x[10] = 0
        x[12:14] = 46
        x[14] = 180
        a = counts(x, 100)
        self.assertEqual(a["dark_ticks"], 3)
        self.assertEqual(a["display_dark_ticks"], 2)
        self.assertEqual(a["display_black_ticks"], 0)
        self.assertEqual(a["bright_ticks"], 1)
        self.assertEqual(playback(x)[10], 100)
        x[9] = 0
        self.assertEqual(counts(x, 100)["display_black_ticks"], 2)

    def test_only_earlier_data_fit_probe(self):
        from phase45.ocular import fit, taps

        rng = np.random.default_rng(456)
        x = rng.standard_normal((40, 6))
        y = x[:, 1] - x[:, 4]
        ok = np.ones(len(y), bool)
        w, b = fit(x, y, ok, 27)
        x[27:] += 20
        y[27:] -= 12
        other, later = fit(x, y, ok, 27)
        np.testing.assert_array_equal(w, other)
        self.assertEqual(b, later)
        box = (250, 135, 72)
        self.assertTrue(set(taps(box, False)).isdisjoint(taps(box, True)))

    def test_probes_exclude_wrap_and_count_both_low(self):
        from phase45.lid_timing import check, inputs

        matrix = np.arange(12).reshape(6, 2)
        self.assertEqual(inputs(matrix, "past_pair")[3].tolist(), [6, 7, 4, 5])
        self.assertEqual(inputs(matrix, "future_pair")[3].tolist(), [6, 7, 8, 9])
        y = np.array([0, 0.5, 0.2, 1, 0.4, 0.5, 0.1])
        mask = np.array([False, True, True, True, True, False, True])
        a = check(y, y, mask, 0, True)
        self.assertEqual((a["low"], a["hits"], a["precision"]), (1, 1, 1))

    def test_recompute_arithmetic_floor(self):
        import pandas as pd

        from phase45.diagnostics import layer_budget
        from phase45.work import reduce

        records = []
        for arm, copies in (("native", 1), ("split", 2)):
            rows = [
                (layer, i, 768 // copies, k, m)
                for layer in range(48)
                for _ in range(4 * copies)
                for i, (k, m) in enumerate(((4096, 16384), (16384, 4096)))
            ]
            records.extend({"arm": arm, **r} for r in reduce(rows, 4, copies))
        d = pd.DataFrame.from_records(records)
        budget = list(layer_budget(d))
        self.assertAlmostEqual(budget[0]["optimistic_ms"], 20, places=2)
        self.assertEqual(budget[0]["current_only_ops"], budget[1]["current_only_ops"])
        d.loc[0, "ops"] += 1
        with self.assertRaises(ValueError):
            list(layer_budget(d))
