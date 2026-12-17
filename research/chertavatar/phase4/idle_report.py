"""Reconcile shortened periods with the original model clock and decoded motion."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from . import clock_report, idle_clock, waiting

JOBS = ("idleturn", "idleother")
CUT = "idlecut"
MODES = idle_clock.MODES
KEY = ["job", "case", "phase", "mode"]
FIELDS = ("change", "face")


def ledger(turn):
    wire = turn["wire_seams"]
    edit = wire["edit"]
    n = wire["attempts"]
    physical = model = end = 0
    kept = []
    onset = -1
    sizes = {}
    marked = -1
    trim = 0
    spent = ahead = 0
    drop = (0, 0)
    if edit:
        marked = edit["model"]
        drop = edit["omit"]
        spent, ahead = edit["elapsed"], edit["through"]
        if (
            turn["mode"] not in MODES[1:]
            or n < 1
            or marked < 57
            or (marked - 25) % 16
            or not np.isfinite(spent + ahead)
            or spent < 0
            or ahead <= 0
            or spent + ahead < 1.70 - 1e-6
            or (turn["mode"] == "even7" and tuple(drop) != (4, 11))
        ):
            raise ValueError("Invalid edit receipt")
    for row, start, digest in zip(
        turn["packets"], wire["model"], wire["hashes"], strict=True
    ):
        at, count, speech, pos, extra = row[:5]
        length = 16 if model else 25
        if speech and onset < 0:
            onset = start
        if start == marked:
            if onset >= 0:
                raise ValueError("Quiet contraction after onset")
            order = idle_clock.visible(drop)
            trim = length - len(order)
        else:
            order = range(length)
        if (
            physical != at
            or start != model
            or count != len(order)
            or len(digest) != 64
            or extra < 0
            or end + extra != pos
            or speech > count * 1920
        ):
            raise ValueError("Unexplained time, speech or video")
        kept.extend(start + i for i in order)
        sizes[start] = int(speech)
        end = pos + count * 960
        physical += count
        model += length
    if (
        kept != wire["kept"]
        or onset < 0
        or (trim > 0) != bool(edit)
        or turn["mode"] not in MODES
        or n < 0
        or (turn["mode"] == MODES[0] and n)
    ):
        raise ValueError("Timed edit disagrees with packets")
    expected = [x for i, x in enumerate(kept) if i % 25 != 24][1:]
    if wire["shown"] != expected or any(
        len(wire[k]) != len(expected)
        or not np.isfinite(wire[k]).all()
        or min(wire[k]) < 0
        for k in FIELDS
    ):
        raise ValueError("Display frame association lost")
    return {
        "start_model": onset,
        "removed": trim,
        "edited_at": marked,
        "first_drop": drop[0],
        "second_drop": drop[1],
        "attempts": n,
        "elapsed": spent,
        "through": ahead,
        "displayed": len(expected) + 1,
    }, sizes


def window(turn, start):
    wire = turn["wire_seams"]
    index = np.searchsorted(wire["shown"], [start, start + 16])
    a, b = map(int, index)
    if b >= len(wire["shown"]) or a >= b or wire["shown"][b] > start + 17:
        raise ValueError("No next displayed join")
    return {k: max(wire[k][a : b + 1]) for k in FIELDS}


def record(job, turns):
    grouped = {}
    for t in turns:
        key = (t["name"], t["phase"])
        if t["mode"] in grouped.setdefault(key, {}):
            raise ValueError("Duplicated replay")
        grouped[key][t["mode"]] = t
    for (name, phase), group in grouped.items():
        if set(group) != set(MODES):
            raise ValueError("Unmatched edit arm")
        results = {m: ledger(t) for m, t in group.items()}
        stamps = {meta["edited_at"] for meta, _ in results.values()} - {-1}
        ref = group[MODES[0]]["wire_seams"]
        index = results[MODES[0]][0]["start_model"]
        source = dict(zip(ref["model"], ref["hashes"], strict=True))
        for m, (info, table) in results.items():
            wire = group[m]["wire_seams"]
            codes = dict(zip(wire["model"], wire["hashes"], strict=True))
            onset = info["start_model"]
            info.update(
                case=name,
                phase=phase,
                mode=m,
                job=job,
                common=min(index, onset),
                on_target=index == onset,
                raw_quiet=all(
                    codes[s] == source[s] for s in codes if s < min(index, onset)
                ),
                raw_speech=codes[onset] == source[index],
            )
            for k in FIELDS:
                info[k] = max((window(group[m], s)[k] for s in stamps), default=0.0)
            info.update(
                windows=len(stamps),
                same_interval=all(table.get(s) == 0 for s in stamps),
            )
            yield info


def dispatch_events(turn):
    """Check send events on the model clock. Keep all physical times in ledger()."""
    from phase3.records.playout import sent_speech

    model = []
    physical = 0
    for n, (p, tick) in enumerate(
        zip(turn["packets"], turn["wire_seams"]["model"], strict=True)
    ):
        expect = 0 if n == 0 else 25 + (n - 1) * 16
        if tick != expect or p[0] != physical or (p[2] and p[1] != 16):
            raise ValueError("Unexpected dispatch timeline")
        model.append((tick, *p[1:]))
        physical += p[1]
    return sent_speech({**turn, "packets": model})


def export(root):
    d = clock_report.paired(root, MODES, JOBS, CUT, dispatch=dispatch_events)
    records = []
    for job in (*JOBS, CUT):
        rr = rows(root / job, "playback.jsonl", "turns")
        if any(r["heap"]["objects"] <= 0 or not r["heap"]["automatic"] for r in rr):
            raise ValueError("Mismatched collection policy")
        records.extend(record(job, rr))
    d["ledger"] = data = pd.DataFrame(records)
    for key, part in (
        ("source", data[data.job != CUT]),
        ("cut_source", data[data.job == CUT]),
    ):
        join = d[key].merge(
            part[waiting.PACKET + ["start_model", "removed"]],
            on=waiting.PACKET,
            validate="1:1",
            how="outer",
        )
        if not (
            join.end_tick.eq(join.start_model + 16).all() and join.prefix.eq(0).all()
        ):
            raise ValueError("Wrong model boundary")
        d[key] = join.assign(end_tick=join.end_tick - join.removed).drop(
            columns=["start_model"]
        )
    d["virtual"] = pd.read_csv(root / "idlegrid.csv")
    d["selection"] = pd.DataFrame(rows(root / "decimate", "steps.jsonl", "rows"))
    return {"idle_" + k: v for k, v in d.items()}


def inspect(data, turns, cuts, marks):
    for i, j in enumerate(JOBS):
        cohort(
            data[data.job == j],
            case=waiting.SOURCES,
            phase=range(2 * i, 32, 4),
            mode=MODES,
        )
    cohort(
        data[data.job == CUT],
        case=["answer"],
        phase=(16, 0, 24, 8, 20, 26, 30, 14),
        mode=MODES,
    )
    edits = data.removed.gt(0)
    if not (
        len(data) == 168
        and data.removed.isin([0, 2]).all()
        and (data.start_model - 25).mod(16).eq(0).all()
        and data.loc[edits, "mode"].isin(MODES[1:]).all()
        and data.first_drop[edits].between(3, 6).all()
        and data.second_drop[edits].between(9, 12).all()
        and data.edited_at[edits].ge(57).all()
        and data.edited_at[edits].lt(data.start_model[edits]).all()
        and (data.through + data.elapsed)[edits].ge(1.70 - 1e-6).all()
        and data.attempts.ge(edits.astype(int)).all()
        and data.groupby(KEY[:-1]).windows.nunique().eq(1).all()
        and data.windows.ge(edits.astype(int)).all()
        and data.displayed.gt(data.start_model.mul(0.90)).all()
        and data[list(FIELDS)].ge(0).all().all()
        and np.isfinite(data.select_dtypes("number")).all().all()
    ):
        raise ValueError("Inconsistent clock evidence")
    x = turns.merge(marks, on=waiting.PACKET, validate="1:1").merge(
        data[data.job != CUT], on=waiting.PACKET, validate="1:1"
    )
    if len(x) != 144 or not x.first_tick.eq(x.start_model - x.removed).all():
        raise ValueError("Playback gained unexplained time")
    eligible = data[data.windows > 0]
    summaries = []
    for mode in MODES:
        g = x[x["mode"] == mode]
        h = data[data["mode"] == mode]
        u = cuts[cuts.method == mode].set_index("phase").sort_index()
        v = cuts[cuts.method == MODES[0]].set_index("phase").sort_index()
        words = g[g["case"] != "search"]
        base = x[(x["mode"] == MODES[0]) & (x["case"] != "search")]
        pairs = words.merge(
            base, on=["case", "phase"], validate="1:1", suffixes=("", "_ref")
        )
        saved = pairs.answer_low_ref - pairs.answer_low
        if not np.allclose(
            saved, pairs.answer_high_ref - pairs.answer_high, equal_nan=True
        ):
            raise ValueError("Content marks changed")
        faster = (saved > 0.05).sum()
        stale = (u.old_motion - v.old_motion).max()
        summaries.append(
            {
                "mode": mode,
                "normal_edits": g.removed.gt(0).sum(),
                "total": h.removed.gt(0).sum(),
                "retries": (h.attempts - h.removed.gt(0).astype(int)).sum(),
                "model_shifts": (~h.on_target).sum(),
                "quiet_diff": (~h.raw_quiet).sum(),
                "onset_diff": (~h.raw_speech).sum(),
                "median": g.delay.median(),
                "p95": g.delay.quantile(0.95),
                "gain": g.gain.mean(),
                "paired": g.gain.median(),
                "earlier": (g.gain > 0.05).sum(),
                "later": (g.gain < -0.05).sum(),
                "content": faster,
                "gaps": g.gaps.max(),
                "cut_gap": u.gap.max(),
                "old_increase": stale,
                "late": g.late.sum(),
                "exact": bool(
                    g.exact.all()
                    and not g[["inserted", "overlap", "resample_peak"]].any().any()
                    and not u[
                        ["sound_after_mute", "late_speech_packets", "sent_prefix_error"]
                    ]
                    .any()
                    .any()
                ),
            }
        )
    s = pd.DataFrame(summaries).set_index("mode")
    view = (
        eligible.groupby("mode")[list(FIELDS)]
        .quantile([0.50, 0.95])
        .unstack()
        .reindex(MODES)
    )
    if len(eligible):
        ref = view.loc[MODES[0]]
        motion = (view.le(ref * 1.05 + 1e-6) & view.le(view.loc["even7"] + 1e-6)).all(
            axis=1
        )
    else:
        motion = False
    s["motion"] = motion
    s["ok"] = (
        s.exact
        & s.motion
        & s.content.ge(16)
        & s.gain.gt(0.05)
        & s.p95.le(s.at["joint7", "p95"] + 0.05)
        & s.late.le(s.at["joint7", "late"])
        & s.gaps.le(0.05)
        & s.cut_gap.le(0.05)
        & s.old_increase.le(40.05)
        & s.quiet_diff.eq(0)
        & s.onset_diff.eq(0)
        & data.groupby("mode").same_interval.all()
    )
    return s, view


def check(load, assess):
    print(decimation(load("idle_selection")).round(5).to_string(index=False))
    print(virtual(load("idle_virtual")).round(3).to_string())
    keys = ("turns", "cuts", "sound", "movies", "source", "cut_source")
    args = [load("idle_" + k) for k in keys]
    marks = assess(*args, modes=MODES, jobs=JOBS, stop_job=CUT)
    for table in inspect(load("idle_ledger"), *args[:2], marks):
        print(table.round(4).to_string())


def virtual(d):
    levels = {
        "case": waiting.SOURCES,
        "phase": range(32),
        "transport": (0.0, 0.04, 0.10),
        "speed": ((0.30, 0.19), (0.33, 0.22), (0.37, 0.25)),
    }
    cohort(
        d.assign(speed=list(zip(d.front, d.suffix, strict=True))),
        mode=MODES[:2],
        **levels,
    )
    keys = ["case", "phase", "front", "suffix", "transport"]
    ctrl, alt = (d[d["mode"] == k].set_index(keys).sort_index() for k in MODES[:2])
    if not (
        ctrl.attempts.eq(0).all()
        and ctrl.edits.eq(0).all()
        and alt.edits.isin([0, 1]).all()
        and alt.attempts.ge(alt.edits).all()
        and d.challenge.eq("normal").all()
        and np.isfinite(d.select_dtypes("number")).all().all()
        and d[["stalls_ms", "late", "exposed_ms", "wait_ms"]].ge(0).all().all()
        and np.allclose(
            ctrl.wait_ms[alt.edits.eq(0)],
            alt.wait_ms[alt.edits.eq(0)],
            rtol=0,
            atol=0.01,
        )
    ):
        raise ValueError("Unexplained virtual gain")
    delta = ctrl.wait_ms - alt.wait_ms
    t = alt.assign(
        gain=delta,
        early=delta.gt(0.05),
        later=delta.lt(-0.05),
        worse_exposure=alt.exposed_ms.gt(ctrl.exposed_ms + 0.05),
        extra_gap=alt.stalls_ms.gt(ctrl.stalls_ms + 0.05),
        extra_late=alt.late.gt(ctrl.late),
    )
    return t.groupby(["case", "transport"]).agg(
        n=("gain", "size"),
        edits=("edits", "sum"),
        early=("early", "sum"),
        later=("later", "sum"),
        minimum=("gain", "min"),
        median=("gain", "median"),
        mean=("gain", "mean"),
        maximum=("gain", "max"),
        exposure=("worse_exposure", "sum"),
        gaps=("extra_gap", "sum"),
        late=("extra_late", "sum"),
    )


OPEN_KEY = ["case", "front", "suffix", "phase", "transport"]
OPEN_TIMES = [
    "wait_ms",
    "stalls_ms",
    "late",
    "exposed_ms",
    "evaluations",
    "max_sent_ms",
]
OPEN_CASES = ("answer", "math", "search")


def openings(d, regular, guarded=False):
    extra = ("gpu", "provider", "wire120") if guarded else ()
    levels = (7, 3) if guarded else (7, 3, 0, 4)
    cohort(
        d,
        case=(*OPEN_CASES, "stress", *extra),
        phase=range(32),
        front=(0.30, 0.33, 0.37),
        transport=(0.0, 0.04, 0.10),
        minimum=levels,
    )
    stress = d["case"].eq("stress")
    single = d["case"].isin(extra)
    if not (
        d["mode"].eq("stream7").all()
        and d.challenge.eq(
            np.where(stress, "combined120", np.where(single, d["case"], "normal"))
        ).all()
        and d.packet_ms.eq(np.where(stress, 100, np.where(single, 80, 0))).all()
        and d.suffix.eq(d.front.map({0.30: 0.19, 0.33: 0.22, 0.37: 0.25})).all()
        and d.active_reserve.eq(0.30).all()
        and d.replace_reserve.eq(0.14).all()
        and d.continuation_lead.eq(4).all()
        and d.deadline_guard.eq(0).all()
        and d.attempts.ge(0).all()
        and d.attempts.le(d.evaluations).all()
        and d.used.between(d.minimum, 7).all()
        and d.used.lt(7).eq(d.attempts.gt(0)).all()
        and d[OPEN_TIMES].ge(0).all().all()
        and d.wait_ms.gt(0).all()
        and np.isfinite(d.select_dtypes("number")).all().all()
    ):
        raise ValueError("Unexpected lookahead trace")
    base = d[d.minimum.eq(7)].set_index(OPEN_KEY).sort_index()
    baseline = regular.set_index(OPEN_KEY).sort_index()[OPEN_TIMES]
    a = base.reindex(baseline.index)[OPEN_TIMES]
    if not (
        len(a) == len(a.index.unique()) and np.allclose(a, baseline, rtol=0, atol=0.01)
    ):
        raise ValueError("Changed baseline schedules")
    summary = []
    for look in levels[1:]:
        alt = d[d.minimum.eq(look)].set_index(OPEN_KEY).sort_index()
        diff = base[OPEN_TIMES] - alt[OPEN_TIMES]
        if diff[alt.attempts.eq(0)].abs().gt(0.01).any().any():
            raise ValueError("No opening yet timing changed")
        view = diff.assign(
            saved=diff.wait_ms.gt(0.05),
            slower=diff.wait_ms.lt(-0.05),
            gap=diff.stalls_ms.lt(-0.05),
            extra=diff.late.lt(0),
            exposure=diff.exposed_ms.lt(-0.05),
            attempted=alt.attempts.gt(0),
            longest=(-diff.stalls_ms).clip(lower=0),
        ).reset_index()
        view["panel"] = view["case"].where(~view["case"].isin(OPEN_CASES), "ordinary")
        panel = view.groupby("panel").agg(
            n=("case", "size"),
            tries=("attempted", "sum"),
            saved=("saved", "sum"),
            mean_gain=("wait_ms", "mean"),
            median_gain=("wait_ms", "median"),
            slower=("slower", "sum"),
            gaps=("gap", "sum"),
            largest_gap_increase=("longest", "max"),
            late=("extra", "sum"),
            exposure=("exposure", "sum"),
        )
        panel["minimum"] = look
        panel["pass_timing"] = bool(
            panel.loc["ordinary", "saved"] >= 0.1 * panel.loc["ordinary", "n"]
            and not panel[["slower", "gaps", "late"]].any().any()
        )
        summary.append(panel)
    return pd.concat(summary).reset_index()


def decimation(d):
    from . import decimate as trial
    from .trajectory_report import PEOPLE

    cohort(d, key=PEOPLE, tick=trial.INTERVALS, job=trial.JOBS, method=trial.METHODS)
    cols = ["whole", "face", "lower"]
    motion = [*cols, *(k + "_path" for k in cols)]
    trim = d.omit.eq(2)
    base = d.method.eq("whole")
    edit = d.method.eq("shown")
    if not (
        d.omit.isin((0, 2)).all()
        and trim[~edit].eq(~base[~edit]).all()
        and d.loc[~trim, ["first_drop", "second_drop"]].eq(0).all().all()
        and d.first_drop[trim].between(3, 6).all()
        and d.second_drop[trim].between(9, 12).all()
        and d.first_drop[d.method.eq("even")].eq(4).all()
        and d.second_drop[d.method.eq("even")].eq(11).all()
        and d.ms[~edit].eq(0).all()
        and d.ms[edit].gt(0).all()
        and d[motion].ge(0).all().all()
        and np.isfinite(d.select_dtypes("number")).all().all()
        and d["clear"].isin([True, False]).all()
        and d.groupby("tick")["clear"].nunique().eq(1).all()
        and all(d[k + "_path"].ge(d[k] - 1e-6).all() for k in cols)
    ):
        raise ValueError("Unexpected duration or metrics")
    for x in d.itertuples():
        pair = (x.first_drop, x.second_drop) if x.omit else None
        phase = x.tick + trial.OFFSET
        ix = trial.shown(phase, pair, adjacent=True)
        if len(ix) - 1 != x.steps or (
            x.method == "shown"
            and x.omit
            and any((phase + j) % 25 == 24 for j in (13, 14, 15, 16))
        ):
            raise ValueError("Invalid visibility or omitted endpoint")
    results = []
    for job, part in d.groupby("job"):
        panels = {
            k: g.set_index(["key", "tick"]).sort_index()
            for k, g in part.groupby("method")
        }
        ref, even, candidate = map(panels.get, ("whole", "even", "shown"))
        changed = candidate.omit.gt(0)
        if not np.allclose(
            candidate.loc[~changed, motion],
            ref.loc[~changed, motion],
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Declined edit differs from original")
        series = cols[:2]
        clock = candidate.ms.quantile(0.95)
        for method, panel in panels.items():
            matched = panel[changed]
            row = {
                "job": job,
                "method": method,
                "n": len(panel),
                "eligible": int(changed.sum()),
                "future_clear": int((changed & candidate["clear"]).sum()),
                "p95_ms": clock,
            }
            peak = matched[series].quantile([0.50, 0.95])
            target = ref.loc[changed, series].quantile([0.50, 0.95])
            fixed = even.loc[changed, series].quantile([0.50, 0.95])
            row.update(
                (f"{k}{pct}", peak.loc[pct / 100, k])
                for k in series
                for pct in (50, 95)
            )
            for k in cols:
                name = k + "_path"
                row[name] = (
                    (matched[name] + 1e-6) / (ref.loc[changed, name] + 1e-6)
                ).median()
            row["passed"] = bool(
                method == "shown"
                and changed.mean() >= 0.5
                and clock < 10
                and (peak <= target * 1.05 + 1e-6).all().all()
                and (peak <= fixed + 1e-6).all().all()
                and all(row[k + "_path"] >= 0.90 for k in cols)
            )
            results.append(row)
    return pd.DataFrame(results)
