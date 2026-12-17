"""Generated fixtures and aggregate evidence. No model, recordings or credentials."""

import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from phase2 import analyze, evidence, figure, schedules, sound
from phase2.traces import load


class PairedReports(unittest.TestCase):
    def test_tone_requires_no_saved_data(self):
        trace = load(None, "pulse")
        self.assertEqual(trace, load(None, "pulse"))
        self.assertEqual(len(trace.chunks), 42)
        loud = []
        for t, part in trace.chunks:
            self.assertEqual(len(part), 4800)
            loud.extend([t] if np.any(np.frombuffer(part, "<i2")) else [])
        self.assertEqual((loud[0], loud[-1]), (0.6, 2.9))
        self.assertNotIn(1.8, loud)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "test"
        self.job.mkdir()
        self.protocol = {
            "traces": {"a": {}},
            "methods": ["two", "stream7"],
            "phases": [0, 4, 7],
        }
        self.data = [
            {
                "name": "a",
                "mode": method,
                "phase": phase,
                "marker_ms": 3640 + phase * 40,
                "delay_ms": delay,
                "voice_ms": 500,
                "delivery_ms": 10,
                "play_ms": 200,
                "cut_ms": None,
                "stages": {"voice": 500, "context": delay - 500},
                "gaps_ms": 0,
                "inserted_ms": 0,
                "overlap_ms": 0,
                "resample_peak": 0,
                "peak_bytes": 540000,
                "arrival_jitter_p95": 1.0,
                "exact": True,
                "errors": [],
                "stats": {},
                "sent_sha": "h",
                "input_sha": "h",
            }
            for method, delays in (
                ("two", [1200, 1000, 3800]),
                ("stream7", [1200, 800, 1600]),
            )
            for phase, delay in zip(self.protocol["phases"], delays, strict=True)
        ]

    def save(self):
        (self.job / "protocol.json").write_text(json.dumps(self.protocol))
        (self.job / "complete.json").write_text(json.dumps({"turns": len(self.data)}))
        (self.job / "playback.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.data)
        )

    def report(self):
        self.save()
        return analyze.playback(self.root, ["test"]).set_index("mode").loc["stream7"]

    def test_paired_delta_is_not_difference_of_medians(self):
        r = self.report()
        self.assertEqual((r.delta_med, r.p50_ms, r.faster, r.slower), (200, 1200, 2, 0))
        self.assertIsNone(r.p95_ms)

    def test_incomplete_grid_and_duplicate_records_fail(self):
        self.data.pop()
        with self.assertRaises(ValueError):
            self.report()
        self.data.append(self.data[0])
        with self.assertRaises(ValueError):
            self.report()

    def test_changed_waveform_fails(self):
        self.data[0]["input_sha"] = "other"
        with self.assertRaises(ValueError):
            self.report()

    def test_word_estimate_never_bridges_inserted_silence(self):
        record = dict(self.data[0], answer_ms=[1230, 1330])
        self.assertEqual(analyze.content_window(record, {}), [1230, 1330])
        for updates in (
            {"inserted_ms": 20},
            {"overlap_ms": 1},
            {"cut_ms": 230},
            {"exact": False},
        ):
            self.assertIsNone(analyze.content_window({**record, **updates}, {}))

    def test_stages_cannot_hide_queue_wait(self):
        self.data[0]["stages"]["voice"] = 0
        with self.assertRaises(ValueError):
            self.report()

    def test_cut_rows_are_distinct_from_ordinary_delay(self):
        for r in self.data:
            r.update(
                cut_ms=180,
                cut_error_ms=0,
                mute_dispatch_ms=1,
                residual_peak=0,
                stale_video_ms=240,
                idle_ms=640,
                gaps_ms=400,
            )
        self.data[0]["errors"] = ["stale"]
        with self.assertRaises(ValueError):
            self.report()
        out = analyze.cuts(self.root, ["test"]).set_index("method")
        self.assertEqual(out.loc["two", "late_speech_packets"], 1)
        self.assertEqual(out.loc["stream7", "stalls"], 3)
        self.assertEqual(out.loc["stream7", "idle_p50"], 640)
        self.data[1]["cut_ms"] = 10
        self.save()
        with self.assertRaises(ValueError):
            analyze.cuts(self.root, ["test"])

    def test_interruption_charges_only_the_remainder_of_the_current_packet(self):
        entry = {
            "marker_ms": 1000,
            "delay_ms": 0,
            "cut_ms": 500,
            "cut_error_ms": 5,
            "idle_ms": 800,
            "gaps_ms": 25,
            "packets": [
                [0, 25, 0, 0],
                [25, 16, 30000, 24000],
                [41, 16, 30720, 39360],
                [57, 16, 0, 55320],
            ],
        }
        self.assertEqual(
            analyze.after_cut(entry),
            {"playing_ms": 135, "later_video_ms": 640, "hold_ms": 25},
        )
        with self.assertRaisesRegex(ValueError, "Inconsistent interruption"):
            analyze.after_cut(dict(entry, gaps_ms=0))

    def test_evidence_export_rejects_extra_string_columns(self):
        frame = pd.DataFrame({"method": ["16+7"], "delay": [3200]})
        evidence.save_numbers(frame, self.root / "simple.csv")
        for change in (
            {"notes": "private"},
            {"notes": pd.Series(["private"], dtype="string")},
            {"method": pd.Series([pd.NA], dtype="string")},
            {"method": "=expression"},
            {"method": "a" * 64},
        ):
            with self.assertRaises(ValueError):
                evidence.save_numbers(frame.assign(**change), self.root / "bad.csv")

    def test_virtual_sweep_keeps_all_phases_and_separates_late_work_from_holds(self):
        df = pd.DataFrame(
            {
                "phase": np.tile(np.arange(32), 32),
                "mode": "standby7",
                "challenge": "test",
                "front": 0.5,
                "suffix": 0.4,
                "packet_ms": 20,
                "transport": 0,
                "continuation_lead": np.repeat(np.arange(1, 33), 32),
                "deadline_guard": 0,
                "active_reserve": 0.3,
                "replace_reserve": 0.14,
                "wait_ms": 1800,
                "late": 0,
                "stalls_ms": 0,
            }
        )
        df.loc[0, "late"] = 1
        table = schedules.reduce_scan("standby", df)
        self.assertEqual((table.late.sum(), table.underruns.sum()), (1, 0))
        df.loc[1, "phase"] = 0
        with self.assertRaisesRegex(ValueError, "scheduling sweep"):
            schedules.reduce_scan("standby", df)

    def test_window_summary_rejects_dropped_doubled_or_reordered_packets(self):
        frame = pd.DataFrame(
            [
                {"key": "c", "shift": 0, "stress": False, "method": m}
                for m in ["temporary", "16+7"]
            ]
        )
        timings = frame.iloc[[0, 1, 1]].assign(tick=[0, 0, 16], ms=[960, 500, 450])
        for partial in (
            timings.iloc[:2],
            timings.iloc[[0, 1, 1]],
            timings.iloc[[0, 2, 1]],
            timings.assign(ms=[960, 500, 0]),
        ):
            with self.assertRaisesRegex(ValueError, "packet timings|clip durations"):
                analyze.window_summary(frame, partial.reset_index(drop=True))

    def test_comparisons_refuse_different_end_of_prompt_markers(self):
        self.data[0]["marker_ms"] += 40
        with self.assertRaises(ValueError):
            self.report()

    def test_recovery_pairs_cover_late_and_immediate_restarts(self):
        trials = [
            {
                "trial": i,
                "mode": mode,
                "cut_ms": cut,
                "rest_ms": rest,
                "reply_ms": duration,
                "new_heard_samples": 24 * duration,
                "followup_ms": 500 + i,
                "cut_error_ms": 0,
                "in_speech_gap_ms": 0,
                "media_gap_ms": 5 if i == 0 else 0,
                "max_snapshots": 4,
                "peak_mib": 40000,
                "released_mib": 35000,
            }
            for mode in ["stream7", "standby7"]
            for i, (cut, rest, duration) in enumerate(evidence.TRIALS)
        ]
        panel = pd.DataFrame(trials)
        self.assertEqual(evidence.recovery_summary(panel).stalls.sum(), 2)
        with self.assertRaises(ValueError):
            evidence.recovery_summary(panel.iloc[1:])
        panel.loc[0, "new_heard_samples"] -= 1
        with self.assertRaises(ValueError):
            evidence.recovery_summary(panel)

    def test_video_bytes_cover_the_same_timeline_only(self):
        row = {
            "video_bytes": [100, 50, 90],
            "packets": [[0, 25, 0], [25, 16, 400], [41, 16, 0]],
            "max_collection_ms": 1.2,
            "max_poll_interval_ms": 12,
        }
        detail = analyze.transport(row)
        self.assertEqual((detail["video_frames"], detail["video_bytes"]), (41, 150))
        with self.assertRaises(ValueError):
            analyze.transport(dict(row, video_bytes=[100, 50]))
        small = pd.DataFrame(
            [
                dict(detail, case="x", panel="codec", phase=i, mode=m)
                for i in range(2)
                for m in ("stream7", "paired7")
            ]
        )
        small.loc[1, "video_bytes"] = 120
        small.loc[3, "video_frames"] += 16
        panel = evidence.transport_summary(
            small, small.rename(columns={"mode": "method"})
        )
        self.assertEqual(panel.matched.tolist(), [1, 1])
        np.testing.assert_allclose(panel.saved_pct, 20)

    def test_decoded_audio_detects_a_missing_tick_and_sound_after_mute(self):
        signal = np.full(10 * 960, 1000, dtype=np.int16)
        altered = signal.copy()
        altered[960:1920] = 0
        for a, b in ((signal, altered), (altered, signal)):
            result = sound.compare(a, b)
            self.assertEqual((result["worst_ms"], result["silent_mismatch"]), (40, 1))
        self.assertGreater(sound.tail(signal, 960)["post_mute_active"], 0)
        signal[960:] = 0
        signal[960] = 255
        result = sound.tail(signal, 960)
        self.assertEqual(result["post_mute_peak"], 255)
        self.assertEqual(result["post_mute_active"], 0)
        self.assertEqual(result["after_100_peak"], 0)
        with self.assertRaises(ValueError):
            sound.tail(signal, len(signal) - 120)


class FrozenEvidence(unittest.TestCase):
    """Lock the reported trial counts, effects and failures to the archived run."""

    @classmethod
    def setUpClass(cls):
        cls.tables = evidence.summary(evidence.HERE)

    def test_playback_starts_known_voice_and_preserves_audio(self):
        summary = self.tables["replies"]
        self.assertEqual(summary.n.sum(), 284)
        main = summary[summary.panel == "main"].set_index(["source", "mode"])
        for key, expected in {
            ("math", "two"): (32, 4100, 4658),
            ("math", "queue7"): (32, 3660, 4218),
            ("math", "stream7"): (32, 3260, 3578),
            ("answer", "two"): (20, 4520, 5042),
            ("answer", "stream7"): (20, 3240, 3524),
        }.items():
            np.testing.assert_allclose(
                main.loc[key, ["n", "p50_ms", "p95_ms"]].to_numpy(float),
                expected,
                atol=0.1,
            )
        self.assertEqual(main.loc[("math", "stream7"), "faster"], 31)
        self.assertEqual(main.loc[("answer", "stream7"), "faster"], 20)
        self.assertEqual(main.loc[("math", "stream7"), "delta_med"], 640)
        self.assertEqual(summary.lost_pcm.sum(), 0)
        self.assertEqual(main.gaps.sum(), 0)
        self.assertEqual(main.xs("stream7", level="mode").max_filter_error.max(), 0)
        joined = summary[summary.panel == "joined"].set_index("mode")
        self.assertEqual(joined.loc["temporary", "p50_ms"], 4520)
        self.assertEqual(joined.loc["stream7", "p50_ms"], 3320)
        self.assertEqual(joined.loc["stream7", "faster"], 8)

    def test_render_deadlines_and_articulation_are_still_release_blockers(self):
        visual = self.tables["renderer"]
        self.assertEqual(visual.clips.sum(), 192)
        self.assertEqual(visual.packets.sum(), 1828)
        selected = visual[(visual.panel == "matched") & (visual.method == "16+7")]
        self.assertEqual(selected.same_rgb.sum(), 32)
        self.assertEqual(selected.late.sum(), 1)
        self.assertTrue((selected.per_32_ratio > 1.8).all())
        self.assertEqual(selected[~selected.stress].mouth_abs_ms.item(), 120)
        short = visual[visual.method.str.startswith("8+")]
        self.assertEqual(short.late.sum(), 528)
        cache = self.tables["cache"]
        self.assertEqual(cache[cache.experiment == "restore"].identical.sum(), 16)
        self.assertEqual(cache[cache.experiment == "prefill"].restored.sum(), 64)
        self.assertEqual(cache[cache.variant == "prefetch"].identical.item(), 16)

    def test_only_deferred_listening_frames_count_toward_queue_savings(self):
        table = self.tables["queue"].set_index("panel")
        self.assertEqual(table.loc["main", "starts"], 32)
        self.assertEqual(table.loc["main", "shorter_wins"], 11)
        self.assertEqual(table.loc["main", "replacement_wins"], 20)
        self.assertEqual(table.replacement_losses.sum(), 0)
        self.assertEqual(table.saved_matches_removed.sum(), 40)
        self.assertEqual(table.loc["main", "shorter_mean_ms"], 440)
        self.assertEqual(table.loc["main", "replacement_mean_ms"], 400)
        self.assertEqual(table.loc["main", "total_mean_ms"], 840)

    def test_interruptions_are_measured_from_real_cuts(self):
        interrupted = self.tables["interruptions"]
        self.assertEqual(interrupted.n.sum(), 144)
        self.assertEqual(interrupted.sound_after_mute.sum(), 0)
        self.assertEqual(interrupted.sent_prefix_errors.sum(), 0)
        self.assertEqual(
            interrupted[interrupted.method != "two"].late_speech_packets.sum(), 0
        )
        main = interrupted[interrupted.panel == "cancel"].set_index("method")
        self.assertAlmostEqual(main.loc["stream7", "idle_p50"], 584.67, delta=0.1)
        self.assertEqual(main.loc["stream7", "stalls"], 10)
        repeat = interrupted[interrupted.panel == "repeat"]
        self.assertGreater(repeat.max_cut_error.max(), 130)
        followups = self.tables["recovery"]
        self.assertEqual(followups.pairs.sum(), 16)
        self.assertEqual(followups.stalls.sum(), 4)
        self.assertEqual(followups.max_speech_gap_ms.max(), 0)

    def test_rollback_keeps_the_uncommitted_suffix_out_of_the_encoder(self):
        films = self.tables["movies"]
        self.assertEqual(films.clips.sum(), 37)
        self.assertLess(films.stamp_error_ms.max(), 0.001)
        d = pd.read_csv(evidence.HERE / "codec.csv")
        self.assertEqual(len(d), 232)
        self.assertEqual(
            d.drop_duplicates(["key", "shift", "method"]).pair_checks.sum(), 84
        )
        midpoint = d[(d.method == "16+7") & (d.tick % 32 == 16)]
        self.assertEqual((midpoint.short > midpoint.native).sum(), 58)

    def test_clock_probe_preserves_costs_charged_before_speech(self):
        clock = self.tables["clock"].set_index("mode")
        self.assertEqual(clock.attempts.sum(), 32)
        self.assertLess(clock.loc["normal", "max_late_ms"], 1)
        self.assertGreater(clock.loc["full", "median_late_ms"], 70)
        self.assertGreater(clock.loc["before", "median_before_ms"], 80)
        self.assertLess(clock.loc["before", "max_late_ms"], 1)
        raw = pd.read_csv(evidence.HERE / "clock.csv")
        with self.assertRaises(ValueError):
            evidence.clock_summary(raw.iloc[1:])
        with self.assertRaises(ValueError):
            evidence.clock_summary(raw.assign(before_ms=0))

    def test_encoder_size_comparison_only_uses_equal_durations(self):
        sizes = self.tables["transport"]
        replies = sizes[sizes.kind == "reply"]
        self.assertEqual(replies.matched.sum(), 8)
        self.assertTrue((replies.saved_pct.between(19, 21)).all())
        ledger = pd.read_csv(evidence.HERE / "replies.csv")
        onset = ledger[ledger.panel == "codec"].pivot(
            index=["case", "phase"], columns="mode", values="delay"
        )
        np.testing.assert_allclose(onset.stream7, onset.paired7, atol=0.1)
        movies = self.tables["movies"]
        self.assertEqual(movies.missing.sum(), 0)
        self.assertLess(movies.onset_error_ms.max(), 0.001)
        sound = self.tables["sound"]
        self.assertEqual(sound.silent_mismatch.sum(), 0)
        self.assertEqual(sound.active_after_cut.sum(), 0)
        self.assertEqual(sound.after_100_peak.max(), 0)

    def test_simulator_reports_underruns_separately_from_missed_replacements(self):
        s = pd.read_csv(evidence.HERE / "schedules.csv")
        self.assertEqual(s.groupby("experiment").n.sum().to_dict(), schedules.EXPECTED)
        stress = s[s.experiment == "stress"]
        self.assertEqual((stress.underruns.sum(), stress.late.sum()), (0, 8))
        spikes = s[(s.challenge == "wire120") & (s["mode"] == "standby7")]
        self.assertEqual(
            spikes.set_index("continuation_lead").underruns.to_dict(),
            {2: 128, 3: 6, 4: 6},
        )

    def test_figure_matches_measured_stages(self):
        with (evidence.HERE / "replies.csv").open(encoding="utf-8", newline="") as src:
            actual = figure.figure(list(csv.DictReader(src)))
        self.assertTrue(ET.fromstring(actual).tag.endswith("svg"))
        self.assertEqual(
            actual, (evidence.HERE / "timing.svg").read_text(encoding="utf-8")
        )

    def test_combined_stress_keeps_a_count_of_gaps_after_replacement(self):
        ledger = pd.read_csv(evidence.HERE / "schedules.csv")
        d = ledger[
            (ledger.experiment == "headroom") & (ledger.challenge == "combined120")
        ]
        arms = d.set_index(["replace_reserve", "continuation_lead"])
        baseline, early, conservative = (
            arms.loc[key] for key in [(0.14, 4), (0.14, 6), (0.26, 6)]
        )
        self.assertEqual(baseline.replacements, 80)
        self.assertEqual(baseline.underruns, baseline.gaps_with_replacement)
        self.assertEqual(baseline.underruns, 80)
        self.assertEqual(early.underruns, 8)
        self.assertEqual(conservative.underruns, 0)
        self.assertGreater(conservative.p50, baseline.p50)
        self.assertGreater(conservative.exposed_ms, baseline.exposed_ms)
        later = ledger[ledger.experiment == "later"]
        control = later[
            (later.continuation_lead == 4) & (later.replace_reserve == 0.14)
        ]
        self.assertEqual(control.underruns.sum(), 312)
        candidate = ledger[
            ledger.experiment.isin(["headroom", "later"])
            & (ledger.continuation_lead == 6)
            & (ledger.replace_reserve == 0.26)
        ]
        self.assertEqual(candidate.n.sum(), 896)
        self.assertEqual(candidate.underruns.sum(), 0)
        self.assertEqual(ledger.n.sum(), 27904)


if __name__ == "__main__":
    unittest.main()
