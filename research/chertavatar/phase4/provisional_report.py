"""Follow the clock, image and state consequences of eight-tick commits."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase1 import TH
from phase2.analyze import rows
from phase3 import panels, report, speech_report
from phase3.records import speech
from phase3.records.common import KEY, cohort, finished

from . import efficiency, episodes, span_report
from .depth import NEW_SEED, OFF_GRID
from .natural import CASES, OFFSETS
from .prompt_length import TRIALS as CLOCK
from .provisional import TRIALS
from .quarter_input import BUDGETS, FRESH, REPEAT, REPEAT_BLOCKS
from .quarter_input import TRIALS as INPUTS
from .studies import ARMS

CONTROL = "cuelast"
ORIGINAL = {CONTROL: ("joint",), **TRIALS}
SOURCES = {**ORIGINAL, **CLOCK, **INPUTS}
BY = ["key", "shift"]


def coverage(root):
    done = finished(root, "qguard", thermal=True)
    d = pd.DataFrame(rows(root / "qguard", "parts.jsonl"))
    if (
        not done["branches"] == len(d) == 12
        or not json.loads((root / "qguard/protocol.json").read_text())["predict_rest"]
    ):
        raise ValueError("Missing rolling checkpoint test")
    # Equality on complete, private buffers is checked in the GPU process.
    return d[["key", "tick", "state_bytes", "agreement"]]


def observations(root, job):
    repeat = job in FRESH
    mode = (FRESH if repeat else SOURCES)[job][0]
    ticks = 16 if mode == "joint" else 8
    limits = BUDGETS.get(mode, (7,) * 4)
    protocol = json.loads((root / job / "protocol.json").read_text())
    meta = finished(root, job, thermal=True)
    if repeat and not (
        protocol["seed_offset"] == NEW_SEED
        and protocol["seed"] == 72591
        and tuple(protocol["shifts"]) == tuple(OFF_GRID)
        and protocol["period_ms"] == 1280
        and protocol["rest_ms"] == 500
        and protocol["cue_cache"]
    ):
        raise ValueError("Unexpected offsets or seed for the short packet repeat")
    bounded = job in INPUTS or job in REPEAT
    if ticks == 8:
        expected = [8, 24, 16, 8] if job != "qstale" else [8] * 4
        proof = {"restorations": 32, "widths": expected}
        if bounded:
            blocks = REPEAT_BLOCKS if repeat else 160
            proof.update(looks=list(limits), reads=[blocks + 1] * 4)
        if not (
            protocol["family"] == job
            and protocol["period_ms"] == 1280
            and protocol["rest_ms"] == (500 if repeat else 1600)
            and protocol["reuse_history"] == "single"
            and protocol["cache_schedule"]
            and protocol["prepared_audio"] == "graph"
            and protocol["cue_cache"]
            and meta["clips"] == 32
            and meta["interventions"] == proof
            and not meta["release"]
            and not meta["graphs"]["eager"]
        ):
            raise ValueError("Renderer or query sizes changed")
    raw = pd.DataFrame(panels.validated(root, job))
    c, p, b = report.comparison(
        root,
        job,
        control=mode,
        window=ticks,
        looks={mode: limits[0]} if bounded else None,
    )
    if set(raw.method) != set(ARMS[job]):
        raise ValueError("Incomplete comparison")
    with patch.dict(speech_report.CHECKS, {job: ARMS[job]}):
        labels = speech_report.trial(root, job)
    data = efficiency.merge(
        c, b, speech.articulation(root, job), labels, efficiency.technical(root, job)
    )
    data = data.merge(c[KEY + ["peak_gib"]], on=KEY, validate="1:1")
    objects = (raw, data, p, b)
    raw, data, p, b = (x[x.method.eq(mode)].copy() for x in objects)
    if not (
        raw.first_ticks.eq(ticks + limits[0]).all()
        and raw.set_index(KEY).ms.to_dict() == p.groupby(KEY).ms.apply(list).to_dict()
    ):
        raise ValueError("Mismatched packet timing")
    return raw.set_index(BY).sort_index(), data.assign(job=job), p.assign(job=job), b


def collect(root, sources, control, spans, prefix):
    acc = {}
    joins = []
    scores = []
    times = []
    for job in sources:
        a, d, t, b = observations(root, job)
        acc[job] = a
        scores.append(d)
        times.append(t)
        joins.append(b[KEY + ["t", "visible"]])
    fields = ["seed", "offset", "pause", "noise_sha", "cut", "portrait", "stress"]
    for job, a in acc.items():
        if not a[fields].equals(acc[control][fields]):
            raise ValueError("Different inputs or final generator state")
    # The same offsets can be inside a normal sixteen-tick response. Keep
    # the score at those locations as the reference for new joins.
    stats = []
    for item in (v for job in spans for v in rows(root / job, "eighth.jsonl")):
        anchor = acc[item["job"]].loc[tuple(item[n] for n in BY)]
        if not all(item[n] == anchor[n] for n in ("method", "offset", "digest")):
            raise ValueError("Broken identity of source picture sequence")
        for v in item["joins"]:
            stats.append(
                {
                    **{n: item[n] for n in KEY},
                    "t": v["t"],
                    "tick": v["t"] + item["offset"],
                    "visible": v["visible"],
                }
            )
    edges = pd.DataFrame(stats)
    actual = pd.concat(joins).set_index([*KEY, "t"]).visible.sort_index()
    at = edges[edges.method.ne("joint") | edges.tick.mod(16).eq(0)]
    if not actual.equals(at.set_index([*KEY, "t"]).visible.sort_index()):
        raise ValueError("Different motion at existing joins")
    pauses = episodes.export(root, tuple(sources))["open_runs"]
    return acc, {
        prefix + "images": pd.concat(scores, ignore_index=True),
        prefix + "speed": pd.concat(times, ignore_index=True),
        prefix + "pauses": pauses[pauses.method.isin([v[0] for v in sources.values()])],
        prefix + "boundaries": edges,
        prefix + "flow": pd.concat(
            [
                span_report.export(root, job_name=job, source=arms)
                for job, arms in spans.items()
            ],
            ignore_index=True,
        ),
    }


def export(root):
    acc, tables = collect(
        root,
        SOURCES,
        CONTROL,
        {"qspan": ORIGINAL, "qduration": CLOCK, "qbudget": INPUTS},
        "preview_",
    )
    proofs = []
    for job, a in acc.items():
        if job != CONTROL:
            proofs.append(
                a[["method"]]
                .assign(equal=a.first_sha.eq(acc["qstale"].first_sha))
                .reset_index()
            )
    if not acc["qfirst"].first_sha.equals(acc["qfurther"].first_sha):
        raise ValueError("Extra audio after the first decision changed its pixels")
    return {
        **tables,
        "preview_state": pd.concat(proofs, ignore_index=True),
        "preview_restore": coverage(root),
        "preview_cues": pd.DataFrame(
            [
                {
                    "key": r["key"],
                    "shift": r["shift"],
                    "method": arms[0],
                    "tick": 8 * i,
                    "ordinary": before,
                    "selected": after,
                    "count": n,
                }
                for job, arms in CLOCK.items()
                for r in rows(root / job, "decisions.jsonl")
                for i, (before, after, n) in enumerate(r["records"])
            ]
        ),
    }


def check(load):
    data, clock, o, b, d, proof, f = (
        load("preview_" + n)
        for n in ("images", "speed", "pauses", "boundaries", "state", "restore", "flow")
    )
    cohort(
        d,
        key=CASES,
        method=[v[0] for v in (TRIALS | CLOCK | INPUTS).values()],
        shift=OFFSETS,
    )
    audit_cues(load("preview_cues"), clock, d)
    if not (
        d[d.method.isin(["stale8", "rolling8", "duration8", "middle8"])].equal.all()
        and d[d.method.eq("startMore")]
        .set_index(BY)
        .equal.sort_index()
        .equals(d[d.method.eq("middleMore")].set_index(BY).equal.sort_index())
        and proof.agreement.all()
        and proof.state_bytes.gt(0).all()
        and proof.key.nunique() == 4
    ):
        raise ValueError("Changed first image sequence or interrupted state")
    cohort(proof, key=proof.key.unique(), tick=[8, 16, 24])
    return compare(data, clock, o, b, f, SOURCES, CONTROL, OFFSETS)


def ending_sensitivity(root):
    """Vary only the generated aperture cutoff. Publish counts, never the tracks."""
    paired = {}
    for job, (arm,) in FRESH.items():
        for row in rows(root / (job + "-sc"), "metrics.jsonl", "clips"):
            if row["method"] != arm:
                continue
            r = episodes.correct(row)
            truth = np.asarray(r["reference"], float)
            ticks = episodes.ending_ticks(r, truth)
            active = ticks[truth[ticks] > TH]
            pred = np.asarray(r["gaps"], float)[active]
            case = paired.setdefault((r["key"], r["shift"]), {})
            if arm in case or not np.isfinite(pred).all():
                raise ValueError("Missing or repeated aperture observations")
            case[arm] = (active, truth[active], pred)

    for (key, shift), case in paired.items():
        t1, y1, first = case["joint"]
        t2, y2, next_ = case["startMore"]
        if not np.array_equal(t1, t2) or not np.array_equal(y1, y2):
            raise ValueError("Unmatched ending measurements")
        for cut in episodes.CUTS:
            a, b = first <= cut, next_ <= cut
            yield {
                "key": key,
                "shift": shift,
                "threshold": cut,
                "active": len(t1),
                "joint": a.sum(),
                "startMore": b.sum(),
                "both": (a & b).sum(),
            }


def check_endings(counts, pauses):
    """Reconcile the locked 0.08 screen before reporting additional cutoffs."""
    cohort(counts, key=CASES, shift=OFF_GRID, threshold=episodes.CUTS)
    arms = ["joint", "startMore"]
    cols = [*arms, "active", "both"]
    d = counts.sort_values(BY + ["threshold"])
    group = d.groupby(BY)
    if not (
        d[cols].mod(1).eq(0).all().all()
        and d[cols].ge(0).all().all()
        and d.active.le(10).all()
        and group.active.nunique().eq(1).all()
        and d.both.le(d[arms].min(axis=1)).all()
        and (d[arms].sum(axis=1) - d.both).le(d.active).all()
        and group[cols].diff().fillna(0).ge(0).all().all()
    ):
        raise ValueError("Inconsistent paired ending counts")
    main = d[d.threshold.eq(TH)].set_index(BY)
    fixed = pauses[pauses.threshold.eq(TH)]
    for arm in arms:
        ref = fixed[fixed.method == arm].set_index(BY).sort_index()
        if not (
            ref.index.equals(main.index)
            and np.array_equal(ref.active_n, main.active)
            and np.array_equal(ref.suppressed, main[arm])
        ):
            raise ValueError("The fixed ending test changed")
    return d.groupby("threshold")[cols].sum()


def repeat_export(root):
    _, tables = collect(root, FRESH, "cuefresh", {"qagainspan": FRESH}, "recheck_")
    tables["recheck_ending"] = pd.DataFrame(ending_sensitivity(root))
    meta = finished(root, "qswitch", thermal=True)
    spec = json.loads((root / "qswitch" / "protocol.json").read_text())
    if meta["branches"] != 16 or not (
        spec["predict_rest"] and spec["variable_right"] and spec["quarters"]
    ):
        raise ValueError("Missing rollback across a variable boundary")
    cols = ["key", "tick", "input_ticks", "state_bytes", "agreement"]
    tables["recheck_restore"] = pd.DataFrame(rows(root / "qswitch", "parts.jsonl"))[
        cols
    ]
    return tables


def repeat_check(load):
    proof = load("recheck_restore")
    cohort(proof, key=CASES[:4], tick=(8, 16, 24, 32))
    if not (
        proof.agreement.isin([True]).all()
        and proof.state_bytes.gt(0).all()
        and proof.input_ticks.eq(np.where(proof.tick.eq(32), 19, 15)).all()
    ):
        raise ValueError("Wrong length or renderer state on rollback")
    return compare(
        *(
            load("recheck_" + n)
            for n in ("images", "speed", "pauses", "boundaries", "flow")
        ),
        FRESH,
        "cuefresh",
        OFF_GRID,
    )


def compare(data, clock, o, b, f, sources, control, phases):
    if not (
        b.visible.ge(0).all()
        and b.tick.mod(8).eq(0).all()
        and not b.duplicated(KEY + ["t"]).any()
        and b.groupby(BY + ["t"]).method.nunique().eq(len(sources)).all()
        and b.groupby(BY + ["t"]).tick.nunique().eq(1).all()
    ):
        raise ValueError("Mismatched display positions")
    _, movement = span_report.compare(
        f, source=sources, control=(control, "joint"), phases=phases
    )
    paired = []
    for job, methods in sources.items():
        mode = methods[0]
        interval = 16 if job == control else 8
        v = data[data.job == job]
        packets = clock[clock.job == job]
        cohort(v, key=CASES, method=methods, shift=phases)
        episodes.inspect(o, v, job, methods=methods, phases=phases)
        if not (
            set(packets.method) == set(methods)
            and v.same_rng.all()
            and v.observed.between(19, 20).all()
            and np.isfinite(v.select_dtypes("number")).all().all()
        ):
            raise ValueError("Mismatch in video or alignment")
        rate = report.timings(v, packets, window=interval).loc[mode]
        if rate.blocks != (REPEAT_BLOCKS if job in FRESH else 160):
            raise ValueError("Incorrect workload")
        x = v.set_index(BY).sort_index()
        q = o[o.job.eq(job) & o.threshold.eq(TH)]
        fresh = b[b.method.eq(mode)]
        adj = fresh[fresh.tick.mod(16).eq(8)].visible.quantile(0.95)
        same = fresh[fresh.tick.mod(16).eq(0)].visible.quantile(0.95)
        if job == control:
            ref, base, old, later = x, q, adj, same
        scale = (
            x[["head", "shoulder", "excursion", "luma_step_p95"]]
            / ref[["head", "shoulder", "excursion", "luma_step_p95"]]
        ).median()
        value = (x[["technical", "larger"]] - ref[["technical", "larger"]]).median()
        lag = x.lag_ms.abs().mean()
        valid = (
            rate.late == 0
            and rate.p95 < 1280
            and scale.excursion >= 0.95
            and min(scale["head"], scale.shoulder) >= 0.9
            and scale.luma_step_p95 <= 1.10
            and adj <= 1.10 * old
            and same <= 1.10 * later
            and q.suppressed.sum() <= base.suppressed.sum()
            and q.long_ms.sum() <= base.long_ms.sum()
            and x.missing.sum() <= ref.missing.sum()
            and x.observed.sum() >= ref.observed.sum()
            and lag <= ref.lag_ms.abs().mean() + 20
            and value.min() >= -0.50
        )
        if job in CLOCK or job in INPUTS or job in REPEAT:
            valid = valid and movement.loc[(job, mode), "norm"].ge(0.9).all()
        paired.append(
            {
                "method": mode,
                "p50": rate.p50,
                "p95": rate.p95,
                "front95": rate.front95,
                "peak": rate.max_ms,
                "late": rate.late,
                **scale.to_dict(),
                **value.to_dict(),
                "extra": adj / old,
                "same": same / later,
                "missed": q.suppressed.sum(),
                "long": q.long_ms.sum(),
                "last": q.late_word.sum(),
                "lag": lag,
                "pass_test": bool(valid) and job != control,
            }
        )
    return pd.DataFrame(paired).set_index("method"), movement


def audit_cues(cues, timing, images):
    selected = [a[0] for a in CLOCK.values()]
    packets = timing[timing.method.isin(selected)]
    ix = [*KEY, "tick"]
    if not (
        len(cues) == len(packets)
        and not cues.duplicated(ix).any()
        and set(cues.method) == set(selected)
        and len(cues.merge(packets[ix], on=ix, validate="1:1")) == len(packets)
        and cues.ordinary.isin([0, 1, 2]).all()
    ):
        raise ValueError("Unmatched cue or changed packet")
    firsts = images.set_index(KEY).equal
    for site, seq in cues.sort_values("tick").groupby(KEY):
        old = 0
        duration = site[KEY.index("method")] == "duration8"
        for item in seq.itertuples():
            active = item.ordinary > 0
            expected = 0 if not active else 1 if old < 2 else 2
            if expected != item.ordinary:
                raise ValueError("Wrong unmodified profile")
            count = old + 1 if active else 0
            if not duration:
                if item.tick % 16 == 8:
                    count = old or int(active)
                elif not active and item.count > 0:
                    count = old + 1
            action = 0 if not count else (1 if count <= (4 if duration else 2) else 2)
            if (
                item.count != count
                or item.selected != action
                or item.tick == 0
                and item.selected == expected
                and not firsts[site]
            ):
                raise ValueError("Prompt duration disagrees with packet history")
            old = count
    return cues.groupby("method").agg(
        boosted=("selected", lambda v: v.eq(1).sum()), packets=("tick", "size")
    )
