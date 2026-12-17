"""Separate idle movement from a sustained open mouth on the verified drift audio."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished
from phase3.voice_clock import DIGITAL, ENERGY, inserted, mask, pause

from . import trajectory_report as base
from .rest import ARMS, CHANGE, LEVEL

MOTION = ("call01", "call02", "call03", "call05", "call08")
KEY = ["job", "key", "method"]
ID = [*KEY, "panel"]
ADAPT = "quiet10"
CENTRE = slice(264, 376)
PHRASE = slice(420, 495)
MATCHED = slice(282, 357)
OTHERS = (slice(31, 89), slice(511, 569), slice(671, 729))
N = base.N


def fixture():
    return pd.DataFrame(
        [
            {
                "blocks": n,
                "active": int(mask(n).sum()),
                "start": inserted(n)[0],
                "stop": inserted(n)[1],
                "first": pause(n)[0],
                "end": pause(n)[1],
                "resume": pause(n, ENERGY)[1],
            }
            for n in (24, 36, 240)
        ]
    )


def checked(root):
    saved = finished(root, "voiceclock")
    expected = fixture()
    data = pd.DataFrame(
        [
            {
                "blocks": r["blocks"],
                "active": r["active"],
                "start": r["inserted"][0],
                "stop": r["inserted"][1],
                "first": r["digital"][0],
                "end": r["digital"][1],
                "resume": r["energy"][1],
            }
            for r in saved["windows"]
            if r["digital"][0] == r["energy"][0]
        ]
    )
    if not data.equals(expected):
        raise ValueError("Active speech markers disagree with source")
    return data


def band(y):
    """2–7 Hz RMS with an energy-corrected taper and the DC term removed."""
    x = np.asarray(y, float)
    if x.ndim != 1 or len(x) < 50 or not np.isfinite(x).all():
        raise ValueError("Need at least two consecutive seconds")
    w = np.hanning(len(x))
    f = np.fft.rfftfreq(len(x), d=1 / 25)
    energy = np.abs(np.fft.rfft(w * (x - np.average(x, weights=w)))) ** 2
    return float(np.sqrt(2 * energy[(f >= 2) & (f <= 7)].sum() / (len(x) * (w @ w))))


def speed(x):
    return np.abs(np.diff(x)).mean()


def series(x):
    gap = x.gap.to_numpy(float)
    if (
        not np.array_equal(x.tick, np.arange(N * 32))
        or not np.isfinite(gap).all()
        or np.any(gap < 0)
    ):
        raise ValueError("Expected consecutive positive measurements")
    y = gap[CENTRE]
    energy = mask(N)
    start = pause(N, ENERGY)[1]
    phrase = band(gap[PHRASE])
    if phrase <= 1e-7:
        raise ValueError("No variation during reference phrase")
    return {
        "quiet": band(y),
        "matched": band(gap[MATCHED]),
        "other": np.median([band(gap[s]) for s in OTHERS]),
        "speed": speed(y),
        "other_speed": np.median([speed(gap[s]) for s in OTHERS]),
        "phrase": phrase,
        "level": np.median(y),
        "ratio": band(y) / phrase,
        "crossings": int(np.count_nonzero(np.diff(y > 0.08))),
        "opens": int((y > 0.08).sum()),
        "voiced": np.ptp(np.quantile(gap[energy], [0.1, 0.9])),
        "restart": np.quantile(gap[start : start + 32], 0.9),
        "old": np.quantile(gap[392:424], 0.9),
    }


def observations(root, job, mirror=True):
    raw = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    modes = base.STUDIES[job]
    cohort(raw, key=base.PEOPLE, method=modes, i=range(N), j=range(32))
    raw["tick"] = 32 * raw.i + raw.j
    items = []
    for (k, m), g in raw.groupby(["key", "method"]):
        x = g.sort_values("tick")
        items.append(
            dict(
                job=job,
                key=k,
                method=m,
                panel="raw",
                **series(x),
                a=x["head"].iloc[CENTRE].median(),
                b=x.shoulder.iloc[CENTRE].median(),
            )
        )
    if mirror:
        rates = {
            (r["key"], r["method"], r["i"]): r["bytes"]
            for r in rows(root / (job + "-view"), "gops.jsonl", "gops")
        }
        records = rows(root / (job + "-mirror"), "mirror.jsonl", "rows")
        if len(records) != len(rates):
            raise ValueError("Unmatched coded pairs")
        current = {}
        for r in records:
            k, m, i = r["key"], r["method"], r["i"]
            a = np.asarray(r["trace"])
            if (
                a.shape != (64, 3)
                or (a < 0).any()
                or not np.isfinite(a).all()
                or rates.pop((k, m, i)) != r["bytes"]
            ):
                raise ValueError("Trace does not match review encoder")
            current.setdefault((k, m), []).extend(
                (32 * i + j, *v) for j, v in enumerate(a)
            )
        for (k, m), data in current.items():
            x = pd.DataFrame(sorted(data), columns=["tick", "gap", "lips", "skin"])
            items.append(
                dict(
                    job=job,
                    key=k,
                    method=m,
                    panel="mirror",
                    **series(x),
                    a=x.lips.iloc[CENTRE].mean(),
                    b=x.skin.iloc[CENTRE].mean(),
                )
            )
    return pd.DataFrame(items).rename(
        columns={"a": "head_or_lip", "b": "body_or_cheek"}
    )


def verify_clock(markers):
    if not markers.reset_index(drop=True).equals(fixture()):
        raise ValueError("Unexpected speech timing")


def verify_observations(observed, jobs=(base.JOB, ADAPT), panels=("raw", "mirror")):
    if (
        set(observed.job) != set(jobs)
        or not np.isfinite(observed.drop(columns=ID)).all().all()
        or not observed.drop(columns=ID).ge(0).all().all()
        or not np.allclose(observed.quiet, observed.ratio * observed.phrase, atol=1e-7)
        or not observed.opens.between(0, 112).all()
        or not observed.crossings.between(0, 111).all()
    ):
        raise ValueError("Invalid quiet speech evidence")
    for job in jobs:
        cohort(
            observed[observed.job == job],
            key=base.PEOPLE,
            method=base.STUDIES[job],
            panel=panels,
        )
    fixed = observed[(observed.method == "fixed") & (observed.panel == "raw")]
    selected = fixed.loc[(fixed.ratio >= 0.1) & (fixed.crossings > 0), "key"]
    # The development set fixes the IDs. Re-selecting active portraits
    # after the new seed would change the population being estimated.
    if jobs != (base.REPEAT,) and sorted(selected) != sorted(list(MOTION) * len(jobs)):
        raise ValueError("Unmatched baseline subset")
    if len(jobs) > 1 and (
        observed[observed.method == "fixed"]
        .groupby(["key", "panel"])
        .nunique()
        .drop(columns="job")
        .ne(1)
        .any()
        .any()
    ):
        raise ValueError("Drift between controls")
    return fixed


def decisions(root, job=ADAPT):
    config = json.loads((root / job / "listening.json").read_text())
    if not (
        config["rows"] == {"attendMiddle": 64}
        and config["video_bytes"] == 512 * 2**20
        and config["audio_equal"] == 192
    ):
        raise ValueError("Cue weights changed")
    signals = pd.DataFrame(rows(root / job, "actions.jsonl"))
    blocks = pd.DataFrame(rows(root / job, "blocks.jsonl", "n")).rename(
        columns={"portrait": "key"}
    )
    source = blocks[blocks.method == "fixed"].set_index(["key", "i"])
    fire = signals[signals.armed].groupby(["key", "method"]).tick.min()
    for (k, m), g in blocks.groupby(["key", "method"]):
        before = fire.get((k, m), 32 * N) // 32
        select = g[g.i < before].set_index(["key", "i"])
        keys = ["sha", "latent", "noise", "sound"]
        if not select[keys].equals(source.loc[select.index, keys]):
            raise ValueError("Trajectory changed before first cue")
    signals["seen"] = signals.gap.notna()
    signals["pair"] = signals.delta.notna()
    return signals.fillna({"gap": 0.0, "delta": 0.0})


def audit_decisions(x):
    cohort(x, key=base.PEOPLE, method=ARMS, tick=range(0, N * 32, 16))
    source = mask(N, DIGITAL, padding=7)
    q = {i: not np.any(source[i : i + 23]) for i in range(0, N * 32, 16)}
    count = (
        x[x.tick.between(CENTRE.start, CENTRE.stop - 1)]
        .groupby(["key", "method"])
        .armed.sum()
        .unstack()
    )
    candidate = x.gap.ge(LEVEL) & x.seen
    expected = (
        x.quiet
        & candidate
        & (x.method.eq("level") | (x.method.eq("motion") & x.pair & x.delta.ge(CHANGE)))
    )
    if not (
        x.quiet.eq(x.tick.map(q)).all()
        and x[~(x.tick - 16).map(q).eq(True) | x.method.eq("fixed")]
        .seen.eq(False)
        .all()
        and x.profile.isin(["quiet", "onset", "speaking"]).all()
        and x.groupby(["key", "tick"]).profile.nunique().eq(1).all()
        and x.loc[x.armed, "profile"].eq("quiet").all()
        and np.isfinite(x[["gap", "delta"]]).all().all()
        and x[["gap", "delta"]].ge(0).all().all()
        and not (x.pair & ~candidate).any()
        and x.loc[~x.seen, "gap"].eq(0).all()
        and x.loc[~x.pair, "delta"].eq(0).all()
        and expected.eq(x.armed).all()
    ):
        raise ValueError("Unexpected resting intervention")
    return count


def contrast(observed, which):
    groups = []
    outcomes = observed[observed.job == which]
    for channel, g in outcomes.groupby("panel"):
        ref = g[g.method == "fixed"].set_index("key").sort_index()
        cols = [
            "quiet",
            "matched",
            "speed",
            "other",
            "other_speed",
            "phrase",
            "voiced",
            "restart",
            "old",
            "head_or_lip",
            "body_or_cheek",
        ]
        for method in sorted(set(g.method) - {"fixed"}):
            pred = g[g.method == method].set_index("key").sort_index()
            for subset, flag in [
                ("active", ref.index.isin(MOTION)),
                ("other", ~ref.index.isin(MOTION)),
                ("all", ref.index.notna()),
            ]:
                a, b = pred[flag], ref[flag]
                rel = a[cols] / b[cols]
                groups.append(
                    dict(
                        method=method,
                        panel=channel,
                        group=subset,
                        n=len(a),
                        wins=int((rel.quiet.lt(1) & rel.speed.lt(1)).sum()),
                        openings=int(a.opens.sum() - b.opens.sum()),
                        ratio_delta=(a.ratio - b.ratio).median(),
                        **rel.median().to_dict(),
                    )
                )
    return pd.DataFrame(groups).set_index(["method", "panel", "group"])


def export(root):
    return {
        **base.export(root, ADAPT),
        **base.export(root, base.REPEAT),
        "rep_decisions": decisions(root, base.REPEAT).rename(
            columns={"profile": "mode"}
        ),
        "rep_rhythm": observations(root, base.REPEAT),
        "voice_clock": checked(root),
        "rest_decisions": decisions(root).rename(columns={"profile": "mode"}),
        "rest_rhythm": pd.concat(
            [observations(root, job) for job in (base.JOB, ADAPT)], ignore_index=True
        ),
    }


def decide(data, rates, motion, switches):
    """Keep the declared subgroup separate from the across-portrait result."""
    reviews = []
    for arm in ARMS[1:]:
        results = motion.loc[arm]
        target = results.loc["raw", "active"]
        quiet = results.loc["raw", "other"]
        full = results.loc["raw", "all"]
        mirror = results.loc["mirror", "active"]
        p, b = (
            data[data.method == m].set_index("key").sort_index() for m in (arm, "fixed")
        )
        preserved = ["head_or_lip", "body_or_cheek", "voiced", "restart"]
        motion_ok = all(0.9 <= r[k] <= 1.15 for r in [target, full] for k in preserved)
        silent_ok = (
            max(target.quiet, target.speed) <= 0.75
            and target.wins >= 3
            and target.matched < 1
            and target.other <= 1
            and mirror.quiet < 1
            and mirror.speed < 1
            and full.openings <= 0
            and quiet.ratio_delta <= 0.01
        )
        static = int(switches.loc[["call07", "call10"], arm].sum())
        quality = (p.quality - b.quality).median()
        source = (p.source - b.source).median()
        light = (p.step / b.step).median()
        seam = (p.seam / b.seam).median()
        p95 = rates.loc[arm, "p95"] / rates.loc["fixed", "p95"]
        support = p.mouth_n.eq(32 * N).all() and b.mouth_n.eq(32 * N).all()
        valid = (
            motion_ok
            and silent_ok
            and support
            and (arm != "motion" or not static)
            and quality >= -0.5
            and source >= -0.005
            and max(light, seam, p95) <= 1.05
            and rates.loc[arm, "late"] == 0
        )
        reviews.append(
            {
                "method": arm,
                "motion": motion_ok,
                "quiet": silent_ok,
                "still": static,
                "covered": support,
                "technical": quality,
                "source": source,
                "step": light,
                "seam": seam,
                "p95": p95,
                "passed": valid,
            }
        )
    return pd.DataFrame(reviews)


def audit(load, *, repeat=False):
    verify_clock(load("voice_clock"))
    study = base.REPEAT if repeat else ADAPT
    prefix = "rep" if repeat else "rest"
    block = "rep" if repeat else "act"
    series_table = load(prefix + "_rhythm")
    verify_observations(series_table, jobs=(study,) if repeat else (base.JOB, ADAPT))
    switches = audit_decisions(
        load(prefix + "_decisions").rename(columns={"mode": "profile"})
    )
    data, rates = base.aligned(
        *(load(block + "_" + v) for v in ("timing", "scores", "motion")), ARMS
    )
    sources = [(study, data)]
    if not repeat:
        sources.append((base.JOB, load("travel_motion")))
    for job, table in sources:
        primary = series_table[
            (series_table.job == job) & (series_table.panel == "raw")
        ]
        matched = primary.merge(
            table, on=base.KEY, validate="1:1", suffixes=("_new", "_old")
        )
        if not (
            len(matched) == len(table)
            and matched.opens_new.eq(matched.opens_old).all()
            and np.allclose(matched.old, matched.restart_old)
        ):
            raise ValueError("Different pause recordings")
    motion = contrast(series_table, study)
    return (
        *(() if repeat else (contrast(series_table, base.JOB),)),
        switches,
        motion,
        rates,
        decide(data, rates, motion, switches),
    )
