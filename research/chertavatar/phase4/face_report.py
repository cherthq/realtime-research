"""Confirm a single fixed display correction on new seeds, before and after coding."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .face_policy import REPEAT, TRIALS, arms
from .face_score import ticks

METRICS = ["chroma", "tail", "detail", "step", "y", "asymmetry"]
PAIRS = ["job", "key", "method"]
PANELS = ["rgb", "coded"]


def check_runtime(frame, n):
    if not (
        frame.groupby(["portrait", "i"])[["latent", "noise", "sound"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and frame.groupby(["portrait", "i"])["rank"].nunique().eq(2).all()
        and frame["rank"].isin([0, 1]).all()
        and frame.silence.eq(frame.i.between(n // 3, n // 2 - 1)).all()
        and np.isfinite(frame[["front", "back"]]).all().all()
        and frame[["front", "back"]].gt(0).all().all()
    ):
        raise ValueError("Mismatched audio, state or timing")


def scores(source, key):
    people, n, seed = TRIALS[key]
    done = finished(source, key, thermal=True)
    path = source / key
    config = json.loads((path / "protocol.json").read_text())
    if not (
        config["methods"] == list(arms(key))
        and config["seed"] == seed
        and config["blocks"] == n
        and config["portraits"] == list(people)
        and config["cue_cache"]
        and config["reuse_history"] == "single"
        and not done["release"]
        and not done["graphs"]["eager"]
    ):
        raise ValueError("Wrong color trial")
    guard = {r["portrait"]: r for r in rows(path, "guards.jsonl")}
    samples = pd.DataFrame(rows(path, "blocks.jsonl", "n"))
    cohort(samples, portrait=people, i=range(n), method=arms(key))
    check_runtime(samples, n)
    if key in REPEAT or key == "upper":
        reference = pd.DataFrame(rows(source / "fresh", "blocks.jsonl", "n"))

        def signature(blocks):
            return (
                blocks[blocks.method == "fixed"]
                .set_index(["portrait", "i"])
                .sort_index()[["sha", "latent", "noise", "sound"]]
            )

        if not signature(reference).equals(signature(samples)):
            raise ValueError("Changed reference trajectory")
    for r in samples[samples.i.eq(0)].itertuples():
        g = guard[r.portrait]
        if (
            g["seed"] != seed + people.index(r.portrait)
            or g["proof"][r.method] != r.sha
        ):
            raise ValueError("Changed warm-up")
    target = key + "-sc"
    complete = finished(source, target)
    if complete["study"] != key or complete["crf"] != 22:
        raise ValueError("Different receiver")
    clips = pd.DataFrame(rows(source / target, "movies.jsonl"))
    cohort(clips, key=people)
    for clip in clips.itertuples():
        start = 32 * (8 if n == 24 else n - 10)
        shown = sum((89 + t) % 25 != 24 for t in range(start, start + 320))
        if (clip.start, clip.shown, clip.name) != (start, shown, clip.key + "-coded"):
            raise ValueError("Wrong recorded motion")
    data = pd.DataFrame(rows(source / target, "trace.jsonl", "rows"))
    index = [t for s in range(0, n * 32, 64) for t in ticks(s)]
    cohort(data, key=people, method=arms(key), panel=PANELS, tick=index)
    gop = pd.DataFrame(rows(source / target, "gops.jsonl"))
    cohort(gop, key=people, method=arms(key), i=range(0, n, 2))
    if not (
        gop.bytes.gt(0).all()
        and np.isfinite(data[METRICS]).all().all()
        and data[METRICS].ge(0).all().all()
        and data["tail"].ge(data.chroma).all()
        and data.gap.dropna().ge(0).all()
    ):
        raise ValueError("Invalid pixel observations")
    data["i"] = data.tick // 32
    return (
        samples.rename(columns={"portrait": "key"})[
            ["key", "method", "i", "rank", "front", "back"]
        ].assign(job=key),
        summarize(data, gop, n).assign(job=key),
    )


def summarize(data, gop, n):
    from phase3.voice_clock import DIGITAL, mask

    result = []
    active = mask(n)
    muted = ~mask(n, DIGITAL)
    for (name, method, panel), g in data.groupby(["key", "method", "panel"]):
        size = gop[gop.key.eq(name) & gop.method.eq(method)]
        speak = ~g.i.between(n // 3, n // 2 - 1)
        lips = g[speak].gap
        audible = g.gap[active[g.tick]]
        silent = g.gap[muted[g.tick]]
        for window, start in (
            [("full", 0), ("last", n - 47)] if n > 24 else [("full", 0)]
        ):
            seg = g[g.i.ge(start)]
            result.append(
                {
                    "key": name,
                    "method": method,
                    "panel": panel,
                    "variant": window,
                    "n": len(seg),
                    "lost": int(g.gap.isna().sum()),
                    "bytes": size.bytes.sum(),
                    "speech": lips.quantile(0.95) - lips.quantile(0.05),
                    "pause": g[~speak].gap.quantile(0.95),
                    "voiced": audible.quantile(0.95) - audible.quantile(0.05),
                    "silent": silent.quantile(0.95),
                    "n_voiced": audible.count(),
                    "n_quiet": silent.count(),
                    "detail": g.detail.median(),
                    "step95": g[g.tick.ne(0)].step.quantile(0.95),
                    **{
                        k: seg[k].median() for k in ("chroma", "tail", "y", "asymmetry")
                    },
                }
            )
    return pd.DataFrame(result)


def export(root, jobs=tuple(TRIALS)):
    speed, display = zip(*(scores(root, k) for k in jobs), strict=True)
    return {
        "face_service": pd.concat(speed, ignore_index=True),
        "face_confirm": pd.concat(display, ignore_index=True),
    }


def audit(speed, display, jobs=tuple(TRIALS)):
    if set(speed.job) != set(jobs) or set(display.job) != set(jobs):
        raise ValueError("Mismatched color cohorts")
    for j in jobs:
        people, n, _ = TRIALS[j]
        block = speed[speed.job.eq(j)]
        cohort(block, key=people, i=range(n), method=arms(j))
        if (
            not block.groupby(["key", "i"])["rank"].nunique().eq(2).all()
            or not block["rank"].isin([0, 1]).all()
        ):
            raise ValueError("Change in treatment order")
        d = display[display.job.eq(j)]
        cohort(
            d,
            key=people,
            method=arms(j),
            panel=PANELS,
            variant=["full"] if n == 24 else ["full", "last"],
        )
        if not (
            d.n.eq(np.where(d.variant.eq("full"), n, 47) * 8).all()
            and d.groupby(["key", "method"]).bytes.nunique().eq(1).all()
            and d.groupby(["key", "method", "panel"])[
                ["lost", "step95", "detail", "speech", "pause"]
            ]
            .nunique()
            .eq(1)
            .all()
            .all()
        ):
            raise ValueError("Wrong face samples")
    if not (
        display.lost.ge(0).all()
        and display.bytes.gt(0).all()
        and np.isfinite(display.select_dtypes("number")).all().all()
        and display[["chroma", "tail", "step95", "speech", "detail", "y"]]
        .gt(0)
        .all()
        .all()
        and display["tail"].ge(display.chroma).all()
        and np.isfinite(speed[["front", "back"]]).all().all()
        and speed[["front", "back"]].gt(0).all().all()
    ):
        raise ValueError("Invalid display observations")
    clock = speed.melt(
        id_vars=PAIRS + ["i"], value_vars=["front", "back"], value_name="ms"
    )
    times = clock.groupby(["job", "method"]).ms.agg(
        n="size",
        median="median",
        p95=lambda s: s.quantile(0.95),
        late=lambda s: s.gt(640).sum(),
    )
    ratios = []
    for j in jobs:
        a, b = (times.loc[j, k] for k in arms(j))
        size = (
            display[
                display.job.eq(j)
                & display.variant.eq("full")
                & display.panel.eq("coded")
            ]
            .groupby("method")
            .bytes.sum()
        )
        ratios.append(
            {
                "job": j,
                "speed95": b.p95 / a.p95,
                "extra": b.late - a.late,
                "data": size[arms(j)[1]] / size[arms(j)[0]],
            }
        )
    cost = pd.DataFrame(ratios).set_index("job")
    cost["budget"] = cost.speed95.le(1.05) & cost.extra.le(0) & cost.data.le(1.05)
    r = paired(display)
    flags = []
    for (job, panel), g in r.reset_index().groupby(["job", "panel"]):
        active = g[g.variant.eq("full" if TRIALS[job][1] == 24 else "last")]
        wins = active["tail"].lt(1).sum()
        ok = g.preserved.all() and cost.loc[job, "budget"]
        if TRIALS[job][1] == 24:
            ok = ok and wins >= 8
        if job == "tinttest":
            ok = (
                ok
                and active[active.key.eq("call02")][["chroma", "tail"]]
                .le(0.90)
                .all()
                .all()
            )
        flags.append(
            {
                "job": job,
                "panel": panel,
                "wins": wins,
                "kept": g.preserved.sum(),
                "rows": len(g),
                "passed": ok,
                "aligned": ok and g.also_aligned.all(),
                "voice_min": g.voiced.min(),
            }
        )
    return times, cost, r, pd.DataFrame(flags)


def paired(display):
    idx = ["job", "key", "panel", "variant"]
    ctrl = display.method.eq("fixed")
    a, b = (display[side].set_index(idx).sort_index() for side in (ctrl, ~ctrl))
    which = ["chroma", "tail", "step95", "detail", "speech", "voiced", "y"]
    r = b[which] / a[which]
    r["lost"] = b.lost - a.lost
    r["dy"] = b.y - a.y
    r["pause_delta"] = b.pause - a.pause
    r["silence_delta"] = b.silent - a.silent
    r["preserved"] = (
        r[["chroma", "tail", "step95", "y"]].le(1.05).all(axis=1)
        & r.detail.ge(0.95)
        & r.speech.ge(0.95)
        & r.lost.le(0)
    )
    r["also_aligned"] = r.preserved & r.voiced.ge(0.95)
    return r


def cadence_export(root, trial="upper"):
    from . import cadence as c

    ix = ["key", "method", "panel", "tick"]
    trace, span = c.SAMPLES[trial]
    setup = finished(root, span)
    if not all(
        finished(root, job).get("source", c.SOURCE) == trial for job in (trace, span)
    ):
        raise ValueError("Wrong color source")
    if setup["crf"] != 20 or setup["spans"] != c.SPANS:
        raise ValueError("Playback encoder differs from control")

    def merged(file, check=False):
        def read(name):
            return pd.DataFrame(rows(root / name, file, "rows" if check else None))

        first, second = read(trace), read(span)
        if check and not first[first.panel.eq("rgb")].reset_index(drop=True).equals(
            second[second.panel.eq("rgb")].reset_index(drop=True)
        ):
            raise ValueError("Raw frames differ between settings")
        return pd.concat([first, second[second.panel.ne("rgb")]], ignore_index=True)

    record = merged("measures.jsonl", True)
    sizes = merged("lengths.jsonl")
    keep = [t for s in range(0, c.BLOCKS * 32, 64) for t in c.displayed(s)]
    cohort(
        record,
        key=c.PEOPLE,
        panel=(*c.PANELS, *c.SPANS),
        method=arms(trial),
        tick=keep,
    )
    cohort(
        sizes,
        key=c.PEOPLE,
        panel=(*c.PANELS, *c.SPANS),
        method=arms(trial),
        i=range(0, c.BLOCKS, 2),
    )
    sparse = (
        pd.DataFrame(rows(root / (trial + "-sc"), "trace.jsonl", "rows"))
        .set_index(ix)
        .sort_index()
    )
    repeat = (
        record[record.panel.isin(PANELS) & record.tick.isin(list(c.sample(0)))]
        .set_index(ix)
        .sort_index()
    )
    if not (
        finished(root, trace)["crf"] == c.PANELS
        and sparse[["gap", "chroma", "tail"]].equals(repeat[["gap", "chroma", "tail"]])
        and np.isfinite(record[METRICS]).all().all()
        and record[METRICS].ge(0).all().all()
    ):
        raise ValueError("Aperture or source changed on identical frames")
    parts = []
    for panel, p in record.assign(i=record.tick // 32).groupby("panel"):
        for label, t in [("every", keep)] + [
            (f"phase{j}", list(c.sample(j))) for j in range(4)
        ]:
            block = summarize(p[p.tick.isin(t)], sizes[sizes.panel.eq(panel)], c.BLOCKS)
            block["variant"] = label
            # Only the complete sequence uses frame-to-frame color changes.
            if label != "every":
                block["step95"] = np.nan
            parts.append(block.assign(job=trial))
    return pd.concat(parts, ignore_index=True)


def cadence_check(data, originals, trial="upper"):
    from phase3.voice_clock import DIGITAL, mask

    from . import cadence as c

    variants = ["every"] + [f"phase{i}" for i in range(4)]
    cohort(
        data,
        job=[trial],
        key=c.PEOPLE,
        method=arms(trial),
        panel=(*c.PANELS, *c.SPANS),
        variant=variants,
    )
    full = data.variant.eq("every")
    if not (
        data.step95.isna().eq(~full).all()
        and data.loc[full, "step95"].gt(0).all()
        and np.isfinite(data.select_dtypes("number").fillna({"step95": 0})).all().all()
        and data[["bytes", "speech", "voiced", "y", "chroma", "detail"]]
        .gt(0)
        .all()
        .all()
        and data["tail"].ge(data.chroma).all()
        and data.lost.eq(0).all()
        and data.groupby(["key", "panel", "method"]).bytes.nunique().eq(1).all()
    ):
        raise ValueError("Invalid display observations")
    ix = ["key", "method", "panel"]
    previous = originals[(originals.job == trial) & originals.variant.eq("full")]
    sparse = data[(data.variant == "phase0") & data.panel.isin(PANELS)]
    for v, d in data.groupby("variant"):
        t = (
            [i for i in range(32 * c.BLOCKS) if (i + 89) % 25 != 24]
            if v == "every"
            else list(c.sample(int(v[-1])))
        )
        if not (
            d.n.eq(len(t)).all()
            and d.n_voiced.eq(mask(c.BLOCKS)[t].sum()).all()
            and d.n_quiet.eq((~mask(c.BLOCKS, DIGITAL)[t]).sum()).all()
        ):
            raise ValueError("Unmatched cadence")
    columns = ["bytes", "speech", "voiced", "chroma", "tail", "detail"]
    pd.testing.assert_frame_equal(
        *[g.set_index(ix).sort_index()[columns] for g in (sparse, previous)],
        check_dtype=False,
        atol=1e-7,
    )
    rows_out = []
    ratios = paired(data[full]).reset_index()
    for panel, p in data.groupby("panel"):
        r = ratios[ratios.panel == panel]
        speech = p.pivot(
            index=["key", "variant"], columns="method", values=["speech", "voiced"]
        )
        delta = speech.xs("upper3", axis=1, level=1) / speech.xs(
            "fixed", axis=1, level=1
        )
        by_bucket = delta.min(axis=1).unstack()
        sparse = by_bucket.drop(columns="every")
        size = p[full.loc[p.index]].groupby("method").bytes.sum()
        wins = int(r["tail"].lt(1).sum())
        ratio = size.upper3 / size.fixed
        rows_out.append(
            {
                "panel": panel,
                "wins": wins,
                "tail": r["tail"].median(),
                "typical": r.chroma.median(),
                "bytes": ratio,
                "worst_step": r.step95.max(),
                "min_speech": r.speech.min(),
                "min_voiced": r.voiced.min(),
                "before": int(sparse.phase0.lt(0.95).sum()),
                "flips": int(
                    (sparse.min(axis=1).lt(0.95) & sparse.max(axis=1).ge(0.95)).sum()
                ),
                "below": int(by_bucket.every.lt(0.95).sum()),
                "kept": int(r.also_aligned.sum()),
                "retained": bool(wins >= 8 and r.also_aligned.all() and ratio <= 1.05),
            }
        )
    return pd.DataFrame(rows_out), ratios
