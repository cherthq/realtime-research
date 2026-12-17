"""Separate long-GC association, deliberate scans and natural play."""

import json

import numpy as np
import pandas as pd

from phase2 import analyze
from phase3.records.common import cohort

from .waiting import PACKET, SOURCES, boundaries, source_control
from .warm import CUTS

PRIOR = {
    "admit": 72,
    "clockother": 48,
    "clockturn": 48,
    "gridhigh": 24,
    "gridlow": 24,
    "isolate": 96,
    "pack": 96,
    "play4": 64,
    "recent": 36,
    "reserve": 48,
    "reserve2": 48,
    "stitch": 72,
    "talk": 60,
    "warmturn": 144,
    "wideplay": 12,
}
BOTH = ("joint7", "heap7")
RUNS = {"heapsweep": BOTH, "heapcut": BOTH, "heapcold": BOTH[:1], "heapwarm": BOTH[1:]}


def history(root):
    values = []
    for job, count in PRIOR.items():
        turns = analyze.rows(root / job, "playback.jsonl", "turns")
        if len(turns) != count or any(t["cut_ms"] is not None for t in turns):
            raise ValueError("Trial coverage changed")
        for t in turns:
            values.append(
                {
                    "job": job,
                    "mode": t["mode"],
                    "case": t["name"],
                    "phase": t["phase"],
                    "gc_ms": t["max_collection_ms"],
                    "poll_ms": t["max_poll_interval_ms"],
                    "gaps": t["gaps_ms"],
                    "jitter": t["arrival_jitter_p95"],
                    "exact": t["exact"],
                }
            )
    return pd.DataFrame(values)


def association(d):
    if (
        d.groupby("job").size().to_dict() != PRIOR
        or d.duplicated(["job", *PACKET]).any()
    ):
        raise ValueError("Wrong observational sample")
    return d.groupby(d.gc_ms >= 100).agg(
        replays=("case", "size"),
        slow=("poll_ms", lambda x: x.ge(100).sum()),
        gaps=("gaps", lambda x: x.gt(0).sum()),
        max_gap=("gaps", "max"),
        poll99=("poll_ms", lambda x: x.quantile(0.99)),
        jitter95=("jitter", lambda x: x.quantile(0.95)),
    )


def export(root):
    regular = ["heapsweep", "heapcold", "heapwarm"]
    sources, probes, movies = [], [], []
    for job, labels in RUNS.items():
        counters = json.loads((root / job / "counters.json").read_text())
        if counters.get("thermal_us") != {"HW": 0, "SW": 0} or counters["replays"] <= 0:
            raise ValueError("Missing execution counters")
        src = source_control(root, job, labels)
        src["job"] = job
        sources.append(src)
        movies.extend(analyze.rows(root / (job + "-sc"), "movies.jsonl", "clips"))
        fixed = (
            json.loads((root / job / "heap.json").read_text())
            if len(labels) == 1
            else None
        )
        for r in analyze.rows(root / job, "playback.jsonl", "turns"):
            info = fixed or r["heap"]
            if (
                ("cycle_freed" in r) != (fixed is None)
                or fixed is None
                and not r["cycle_freed"]
                or not info["automatic"]
            ):
                raise ValueError("Collection policy or scope changed")
            if job == "heapcut" and r["cut_error_ms"] < 0:
                raise ValueError("Need a signed cut offset for early cancellations")
            probes.append(
                {
                    "job": job,
                    "case": r["name"],
                    "phase": r["phase"],
                    "mode": r["mode"],
                    "order": len(probes),
                    "forced": r.get("forced_ms", 0),
                    "lateness": r.get("start_late_ms", 0),
                    "objects": info["objects"],
                    "snapshot": info["freeze_ms"],
                    "cleanup": info["collect_ms"],
                }
            )
    info = pd.DataFrame(probes).merge(
        pd.concat(sources), on=["job", *PACKET], validate="1:1"
    )
    info["stress"] = info.job.isin(["heapsweep", "heapcut"])
    outputs = {}
    t = analyze.playback_trials(root, regular[:1])
    n = analyze.playback_trials(root, regular[1:])
    if pd.concat([t, n]).groupby("case").input_sha.nunique().max() != 1:
        raise ValueError("Changed replay samples")
    for data, key, stress in [(t, "forced", True), (n, "ambient", False)]:
        analyze.playback_summary(data, control="joint7")
        data = data.drop(columns="input_sha")
        meta = info[(info.stress == stress) & ~info.job.eq("heapcut")]
        limits = boundaries(data, meta, BOTH)
        outputs[key] = data.merge(meta, on=PACKET, validate="1:1").merge(
            limits.drop(columns="prefix"), on=PACKET, validate="1:1"
        )
    c = analyze.cut_trials(root, ["heapcut"]).rename(columns={"method": "mode"})
    outputs["cuts"] = c.merge(info[info.job == "heapcut"], on=PACKET, validate="1:1")
    outputs["movies"] = pd.DataFrame(movies)
    return {
        "heap_history": history(root),
        **{"heap_" + k: v for k, v in outputs.items()},
    }


def verify(history, forced, ambient, cuts, movies):
    prior = association(history)
    for job, labels in RUNS.items():
        docs = movies[movies.job == job]
        cohort(
            docs,
            method=labels,
            phase=[16],
            name=["answer"] if job == "heapcut" else SOURCES,
        )
    if set(movies.job) != set(RUNS):
        raise ValueError("Unknown replay")
    t = pd.concat([forced, ambient, cuts])
    if not (
        t.objects.gt(0).eq(t["mode"].eq("heap7")).all()
        and t.forced.gt(0).eq(t.stress).all()
        and (t.forced <= t.gc_ms + 0.25).all()
        and t.stress.eq(t.job.isin(("heapsweep", "heapcut"))).all()
        and np.isfinite(t[["poll_ms", "gc_ms", "forced", "lateness", "cleanup"]])
        .all()
        .all()
        and t.cleanup.gt(0).all()
        and t.poll_ms.gt(0).all()
        and sorted(t.order) == list(range(len(t)))
        and set(forced.job) == {"heapsweep"}
        and set(ambient.job) == {"heapcold", "heapwarm"}
        and set(cuts.job) == {"heapcut"}
        and cuts.cut.eq(cuts.phase.map(CUTS)).all()
        and ambient.groupby("job").objects.nunique().max() == 1
    ):
        raise ValueError("Inconsistent scan arm")
    for k in (forced, ambient):
        cohort(k, case=SOURCES, phase=range(0, 32, 4), mode=BOTH)
    cohort(cuts, case=["answer"], phase=CUTS, mode=BOTH)
    timing = (
        pd.concat([forced, ambient])
        .groupby(["stress", "mode"])
        .agg(
            n=("phase", "size"),
            scan50=("forced", "median"),
            gc95=("gc_ms", lambda x: x.quantile(0.95)),
            slow=("poll_ms", lambda x: x.ge(100).sum()),
            poll95=("poll_ms", lambda x: x.quantile(0.95)),
            p50=("delay", "median"),
            p95=("delay", lambda x: x.quantile(0.95)),
            gaps=("gaps", lambda x: x.gt(0).sum()),
            exact=("exact", "sum"),
            late=("late", "sum"),
            memory=("peak_gib", "max"),
        )
    )
    stops = (
        cuts.assign(from_request=cuts.cut_error + cuts.old_motion)
        .groupby("mode")
        .agg(
            slow=("poll_ms", lambda x: x.ge(100).sum()),
            cut50=("cut_error", "median"),
            cut_max=("cut_error", "max"),
            mute_max=("mute", "max"),
            old_max=("old_motion", "max"),
            planned_max=("from_request", "max"),
            sound=("sound_after_mute", "sum"),
            late=("late_speech_packets", "sum"),
            gap=("gap", "max"),
        )
    )
    return prior, timing, stops
