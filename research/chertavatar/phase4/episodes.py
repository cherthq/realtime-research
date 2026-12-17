"""How long and how concentrated are the threshold crossings?

Every comparison uses the original speaker's quiet mask at the historical
threshold. Vary only the predicted aperture cutoff, so denominator changes
cannot explain a result. Never interpolate a missing face or bridge a
nonquiet reference. Durations hold the previous visible frame at the 24
FPS cap and stop at the editing boundary.
"""

import numpy as np
import pandas as pd

from phase1 import TH
from phase2.analyze import rows
from phase3.media_clock import correct
from phase3.records.common import cohort
from phase3.regions import DECREASE

from .depth import CHECKS, OFF_GRID
from .natural import CASES, CUES, OFFSETS
from .studies import ARMS

CUTS = (0.05, 0.065, TH, 0.095, 0.11)
STUDIES = {
    **CHECKS,
    "mouthmap": CUES,
    "factor": ARMS["factor"],
    "closing": ARMS["closing"],
    "holdword": ARMS["holdword"],
    "tailgain": ARMS["tailgain"],
    "cueread": ARMS["cueread"],
    "cuelast": ARMS["cuelast"],
    "gapcode": ARMS["gapcode"],
    "solvergates": ARMS["solvergates"],
    "releasecue": DECREASE,
}
INDEX = ["key", "shift", "method"]
DURATION = 160


def events(selected, duration):
    """Return contiguous run lengths on the visible clock, in ms."""
    if selected.dtype != bool or duration.shape != selected.shape or duration.ndim != 1:
        raise ValueError("Unpaired visibility and duration masks")
    if not np.isin(duration, (40, 80)).all():
        raise ValueError("Unsupported timebase")
    borders = np.diff(np.r_[False, selected, False].astype(int))
    starts = np.flatnonzero(borders == 1)
    ends = np.flatnonzero(borders == -1)
    cumulative = np.r_[0, np.cumsum(duration)]
    return cumulative[ends] - cumulative[starts]


def ending_ticks(record, truth):
    """Displayed ticks with a source label during the 400 ms before a pause."""
    end = round(25 * record["pause"][0])
    prior = np.arange(max(0, end - 10), end)
    prior = prior[(89 + record["offset"] + prior) % 25 != 24]
    prior = prior[np.isfinite(truth[prior])]
    if len(prior) < 8:
        raise ValueError("Too little observed speech before a pause")
    return prior


def study(row):
    record = correct(row)
    gap = np.asarray(record["gaps"], float)
    truth = np.asarray(record["reference"], float)
    if truth.ndim != 1 or gap.ndim != 1 or len(truth) < len(gap):
        raise ValueError("Unaligned motion readouts")
    left = round(25 * record["pause"][0]) + 3
    edge = record["cut"]
    if not 0 <= left < edge <= len(gap):
        raise ValueError("Missing quiet interval")
    tick = np.arange(left, edge)
    shown = tick[(89 + record["offset"] + tick) % 25 != 24]
    duration = 40 * np.diff(np.r_[shown, edge])
    quiet = truth[shown] <= TH
    estimated = gap[shown]
    valid = np.isfinite(estimated)
    margin = np.where(valid & quiet, np.maximum(estimated - TH, 0), 0.0)
    total = duration[quiet].sum()
    # Evaluate *before* the end of speech as well. Suppressing genuine
    # articulation would give a misleading win in a silence-only test.
    prior = ending_ticks(record, truth)
    previous = gap[prior]
    active = truth[prior] > TH
    if not np.isfinite(previous).all():
        raise ValueError("Track loss during the final 400 ms")
    for threshold in CUTS:
        hit = valid & quiet & (estimated > threshold)
        lengths = events(hit, duration)
        yield {
            **{k: record[k] for k in INDEX},
            "stress": record["stress"],
            "threshold": threshold,
            "quiet_n": quiet.sum(),
            "available": total,
            "missing": (quiet & ~valid).sum(),
            "false_open": hit.sum(),
            "late_word": np.mean(np.abs(previous - truth[prior])),
            "active_n": active.sum(),
            "suppressed": (active & (previous <= TH)).sum(),
            "near_stop": duration[hit & (shown < left + 7)].sum(),
            "near_voice": duration[hit & (shown >= edge - 5)].sum(),
            "above_ms": lengths.sum(),
            "runs": len(lengths),
            "sustained": (lengths >= DURATION).sum(),
            "max_ms": lengths.max(initial=0),
            "long_ms": lengths[lengths >= DURATION].sum(),
            "excess": np.dot(margin, duration),
        }


def export(root, jobs=tuple(STUDIES)):
    return {
        "open_runs": pd.DataFrame(
            dict(job=j, **d)
            for j in jobs
            for r in rows(root / (j + "-sc"), "metrics.jsonl", "clips")
            for d in study(r)
        )
    }


def inspect(t, source, j, *, methods=None, phases=None):
    group = t[t.job.eq(j)]
    cohort(
        group,
        key=CASES,
        shift=phases if phases is not None else (OFF_GRID if j in CHECKS else OFFSETS),
        method=methods if methods is not None else STUDIES[j],
        threshold=CUTS,
    )
    numeric = group.select_dtypes("number")
    x = group[group.threshold.eq(TH)]
    checks = ["false_open", "quiet_n", "stress"]
    original = source.set_index(INDEX)[checks].sort_index()
    pd.testing.assert_frame_equal(
        original, x.set_index(INDEX)[checks].sort_index(), check_dtype=False
    )
    ordered = group.sort_values("threshold").groupby(INDEX)
    if not (
        np.isfinite(numeric).all().all()
        and numeric.ge(0).all().all()
        and group.groupby(["key", "shift"])[["quiet_n", "available", "stress"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and group.missing.add(group.false_open).le(group.quiet_n).all()
        and group.above_ms.between(40 * group.false_open, 80 * group.false_open).all()
        and group.above_ms.le(group.available).all()
        and group.near_stop.add(group.near_voice).le(group.above_ms).all()
        and group.active_n.ge(group.suppressed).all()
        and ordered[["active_n", "late_word", "suppressed"]].nunique().eq(1).all().all()
        and group.long_ms.between(DURATION * group.sustained, group.above_ms).all()
        and group.runs.between(group.sustained, group.false_open).all()
        and group.max_ms.between(0, group.above_ms).all()
        and group.max_ms.ge(DURATION).eq(group.sustained.gt(0)).all()
        and group.max_ms.eq(0).eq(group.false_open.eq(0)).all()
        and ordered[["above_ms", "max_ms", "long_ms", "false_open"]]
        .diff()
        .fillna(0)
        .le(0)
        .all()
        .all()
        and ordered[["excess", "missing"]].nunique().eq(1).all().all()
    ):
        raise ValueError("Inconsistent episode duration or reference mask")
    return group.groupby(["threshold", "method"]).agg(
        n=("key", "size"),
        quiet=("quiet_n", "sum"),
        above=("false_open", "sum"),
        missing=("missing", "sum"),
        ms=("above_ms", "sum"),
        long_ms=("long_ms", "sum"),
        longest=("max_ms", "max"),
        episodes=("sustained", "sum"),
        clips=("sustained", lambda v: (v > 0).sum()),
        excess=("excess", "sum"),
        stop_ms=("near_stop", "sum"),
        before_ms=("near_voice", "sum"),
        late_word=("late_word", "median"),
        missed=("suppressed", "sum"),
    )


def contrasts(t, job, arm, base):
    group = t[t.job.eq(job)]
    pairs = group.pivot(
        index=["threshold", "key", "shift"], columns="method", values="false_open"
    )
    delta = pairs[base] - pairs[arm]
    r = []
    for threshold, all_cases in delta.groupby(level=0):
        a = all_cases.droplevel(0)
        identity = a.index.get_level_values("key").str[-6:]
        source = a.index.get_level_values("key").str[5]
        if len(a) != 32 or a.isna().any():
            raise ValueError("Missing experimental arm")
        left = [a[source != k].sum() for k in source.unique()]
        r.append(
            {
                "threshold": threshold,
                "better": a.gt(0).sum(),
                "tied": a.eq(0).sum(),
                "worse": a.lt(0).sum(),
                "net": a.sum(),
                "except_two": a.nsmallest(30).sum(),
                "least_loo": min(left),
                "most_loo": max(left),
                **a.groupby(identity).sum().to_dict(),
            }
        )
    return pd.DataFrame(r)


def edges(t, job="closing"):
    """Protect both sides of the pause in the early closure comparison."""
    cells = t[t.job.eq(job) & t.threshold.eq(TH)]
    if job in CHECKS:
        wide = t[t.job == "cuefresh"]
        wide_ticks = wide[wide.threshold == TH]
        if not len(wide_ticks):
            raise ValueError("Missing wide depth control")
        test = check_edges(cells, against="joint")
        totals = cells.groupby("method").long_ms.sum()
        baseline = wide_ticks.groupby("method").long_ms.sum()
        drop = baseline["joint"] - baseline["tailRamp"]
        test["retains"] = (drop > 0) & ((totals["joint"] - totals) >= 0.90 * drop)
        test["duration"] = totals <= 0.25 * totals["joint"]
        test["region"] = totals < baseline["above28"]
        counts = cells.groupby("method").suppressed.sum()
        test["no_more_misses"] = counts <= counts["joint"]
        times = (
            t[(t.job == job) & (t.threshold != TH)]
            .groupby(["method", "threshold"])
            .above_ms.sum()
            .unstack()
        )
        test["alternative_cuts"] = (times <= times.loc["joint"]).all(axis=1)
        return test
    if job in ("cueread", "cuelast"):
        test = check_edges(cells, against="joint")
        totals = cells.groupby("method").long_ms.sum()
        reduction = totals["joint"] - totals
        test["retains"] = (reduction["tailRamp"] > 0) & (
            reduction >= 0.90 * reduction["tailRamp"]
        )
        counts = cells.groupby("method").suppressed.sum()
        test["no_more_misses"] = counts.le(counts["tailRamp"])
        return test
    test = check_edges(cells, against="tailFull" if job == "tailgain" else "cueLip")
    if job in ("holdword", "solvergates", "tailgain"):
        total = cells.groupby("method").long_ms.sum()
        test["shorter"] = total.le(total.loc["joint"] * 0.25)
        if job == "tailgain":
            misses = cells.groupby("method").suppressed.sum()
            previous = t[
                t.job.eq("holdword") & t.threshold.eq(TH) & t.method.eq("holdStart")
            ]
            if len(previous) != len(cells[cells.method.eq("joint")]):
                raise ValueError("Need the complete word-guard comparison")
            test["specific"] = misses.lt(misses.loc["tailFull"]) & total.lt(
                previous.long_ms.sum()
            )
            test.loc["tailRamp", "specific"] &= bool(
                total.loc["tailRamp"] < total.loc["tailHalf"]
                and misses.loc["tailRamp"] <= misses.loc["tailHalf"]
            )
        if job == "solvergates":
            test["specific"] = total.lt(total.loc[["firstLip", "secondUp"]].min())
    return test


def check_edges(cells, *, against="cueLip"):
    summary = cells.groupby(["method", "stress"]).agg(
        active=("active_n", "sum"),
        misses=("suppressed", "sum"),
        late=("late_word", "median"),
        runs_ms=("long_ms", "sum"),
    )
    base = summary.loc["joint"]
    if set(base.index) != {False, True} or not base.active.gt(0).all():
        raise ValueError("Missing active samples before quiet")
    tests = []
    for method, panel in summary.groupby(level="method"):
        group = panel.droplevel("method")
        if not group.active.equals(base.active):
            raise ValueError("Unequal final-word eligibility")
        tests.append(
            {
                "method": method,
                "ending": bool(
                    (
                        group.misses.le(base.misses) & group.late.le(1.05 * base.late)
                    ).all()
                ),
                "shorter": bool(
                    group.runs_ms.sum() < summary.loc[against].runs_ms.sum()
                ),
            }
        )
    return pd.DataFrame(tests).set_index("method")


def last_word(root):
    """Share aperture samples around the cutoff without exporting the media."""
    records = []
    for item in rows(root / "tailgain-sc", "metrics.jsonl", "clips"):
        row = correct(item)
        truth = np.asarray(row["reference"], float)
        for tick in ending_ticks(row, truth):
            if truth[tick] > TH:
                records.append(
                    {
                        "key": row["key"],
                        "shift": row["shift"],
                        "tick": tick,
                        "truth": truth[tick],
                        "method": row["method"],
                        "gap": row["gaps"][tick],
                    }
                )
    return (
        pd.DataFrame(records)
        .pivot(index=["key", "shift", "tick", "truth"], columns="method", values="gap")
        .reset_index()
    )


def sensitivity(table, words):
    """Keep reference eligibility and pairing fixed across detector cutoffs."""
    selected = table[(table.job == "tailgain") & (table.threshold == TH)]
    methods = STUDIES["tailgain"]
    cohort(selected, key=CASES, shift=OFFSETS, method=methods)
    ids = ["key", "shift"]
    values = words[[*methods, "truth"]]
    samples = selected.pivot(index=ids, columns="method", values="active_n")
    grouped = words.groupby(ids)
    counts = grouped.size().reindex(samples.index, fill_value=0)
    errors = words[list(methods)].le(TH).groupby([words.key, words["shift"]]).sum()
    if not (
        np.isfinite(values).all().all()
        and values.ge(0).all().all()
        and words.truth.gt(TH).all()
        and not words.duplicated([*ids, "tick"]).any()
        and len(words) == counts.sum()
        and samples.eq(counts, axis=0).all().all()
        and selected.pivot(index=ids, columns="method", values="suppressed")
        .eq(errors.reindex(samples.index, fill_value=0))
        .all()
        .all()
    ):
        raise ValueError("Inconsistent final-word samples")
    return pd.DataFrame(
        {
            cut: values[list(methods)].le(cut).sum()
            for cut in (0.065, 0.070, 0.075, TH, 0.085, 0.09, 0.095)
        }
    ).T


def onset(clock, gap, end, threshold):
    """First two visible openings, encoded as bins 0..15. 16 means no pair."""
    crossed = (gap > threshold) & (clock >= end - 7) & (clock < end + 10)
    accepted = crossed & np.r_[crossed[1:], False]
    return int(clock[accepted][0] - end + 7) if accepted.any() else 16


def motion_record(sample, ref):
    """Quantify rates on displayed transitions. Check the editor's original mask."""
    from .pause_pixels import time_grid

    clock = np.asarray(time_grid(len(ref["gaps"]), ref["offset"]))
    sample = sample.sort_values("tick")
    value = sample[["gap", "mouth", "cheek"]].to_numpy(float)
    if not (
        np.array_equal(sample.tick, clock)
        and np.isfinite(value[0, 0])
        and np.isnan(value[0, 1:]).all()
        and np.isfinite(value[1:]).all()
        and np.all(value[1:] >= 0)
    ):
        raise ValueError("Unsupported or incomplete pixel track")
    gap = np.full(len(ref["gaps"]), np.nan)
    gap[clock] = value[:, 0]
    fixed = next(r for r in study(dict(ref, gaps=gap)) if r["threshold"] == TH)
    row = {
        k: v
        for k, v in fixed.items()
        if k
        in (
            "quiet_n",
            "available",
            "active_n",
            "long_ms",
            "above_ms",
            "suppressed",
            "false_open",
        )
    }
    intervals = np.diff(clock)
    speed = np.diff(value[:, 0]) / intervals
    start, end = [round(25 * t) for t in ref["pause"]]
    source = np.asarray(correct(ref)["reference"], float)
    masks = {
        "before": (clock >= start - 10) & (clock < start),
        "pause": (clock >= start + 3) & (clock < ref["cut"]) & (source[clock] <= TH),
        "after": (clock >= end) & (clock < end + 10),
    }
    # Follow-up only. Keep the original decision on the entire mask.
    masks["inside"] = masks["pause"] & (clock >= start + 6) & (clock <= end - 7)
    moving = masks["pause"][1:] & masks["pause"][:-1]
    energy = speed**2 * intervals
    row["rate_energy"] = energy[moving].sum()
    row["end_energy"] = energy[moving & (clock[1:] >= end - 6)].sum()
    row["total_ticks"] = int(intervals[moving].sum())
    for level in (0.065, TH, 0.095):
        tag = str(round(level * 1000))
        row["reference" + tag] = onset(clock, source[clock], end, level)
        row["return" + tag] = onset(clock, value[:, 0], end, level)
    for part, active in masks.items():
        valid = active[1:] & active[:-1]
        if valid.sum() < (5 if part == "inside" else 6):
            raise ValueError("Insufficient consecutive track")
        row[part + "_pairs"] = int(valid.sum())
        dt = intervals[valid]
        row[part + "_gap"] = np.sqrt(np.average(speed[valid] ** 2, weights=dt))
        for j, name in enumerate(("mouth", "cheek"), 1):
            row[part + "_" + name] = np.sum(value[1:, j][valid]) / dt.sum()
    return row


def pixel_export(root):
    truth = {
        (r["key"], r["shift"]): r
        for r in rows(root / "tailgain-sc", "metrics.jsonl", "clips")
        if r["method"] == "joint"
    }
    frames = pd.DataFrame(rows(root / "pausepixels", "tracks.jsonl", "rows"))
    columns = [*INDEX, "panel"]
    return pd.DataFrame(
        {**dict(zip(columns, key, strict=True)), **motion_record(g, truth[key[:2]])}
        for key, g in frames.groupby(columns)
    )


def pixels(track, raw):
    from .pause_pixels import ARMS, PANELS

    cohort(track, key=CASES, shift=OFFSETS, method=ARMS, panel=PANELS)
    response = raw[
        (raw.job == "tailgain") & raw.threshold.eq(TH) & raw.method.eq("joint")
    ]
    ids = ["key", "shift"]
    checks = ["quiet_n", "active_n", "available"]
    merged = track.merge(
        response[ids + checks], on=ids, suffixes=("", "_raw"), validate="many_to_one"
    )
    numbers = track.select_dtypes("number")
    if not (
        all(merged[c].eq(merged[c + "_raw"]).all() for c in checks)
        and np.isfinite(numbers).all().all()
        and numbers.ge(0).all().all()
        and track.long_ms.le(track.above_ms).all()
        and track.above_ms.le(track.available).all()
        and track.false_open.le(track.quiet_n).all()
        and track.suppressed.le(track.active_n).all()
        and track.end_energy.le(track.rate_energy + 1e-10).all()
        and np.allclose(
            track.rate_energy, track.total_ticks * track.pause_gap**2, atol=1e-7
        )
        and track.groupby(ids)[
            [
                "before_pairs",
                "pause_pairs",
                "after_pairs",
                "inside_pairs",
                "total_ticks",
                "reference80",
            ]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
    ):
        raise ValueError("Inconsistent mask or motion panel")
    results = []
    for panel, s in track.groupby("panel"):
        base, arm = [s[s.method == v].set_index(ids).sort_index() for v in ARMS]
        ratios = {}
        for part in ("before", "pause", "after", "inside"):
            for variable in ("gap", "mouth", "cheek"):
                k = part + "_" + variable
                if base[k].mean() <= 0:
                    raise ValueError("No measured motion")
                ratios[k] = arm[k].mean() / base[k].mean()
        quiet = all(ratios["pause_" + v] <= 0.8 for v in ("gap", "mouth"))
        spoke = all(
            ratios[p + "_" + v] >= 0.95
            for p in ("before", "after")
            for v in ("gap", "mouth")
        )
        results.append(
            {
                "panel": panel,
                "base_ms": base.long_ms.sum(),
                "test_ms": arm.long_ms.sum(),
                "base_miss": base.suppressed.sum(),
                "test_miss": arm.suppressed.sum(),
                "more_misses": int(arm.suppressed.gt(base.suppressed).sum()),
                "less_gap": int(arm.pause_gap.lt(base.pause_gap).sum()),
                "less_pixel": int(arm.pause_mouth.lt(base.pause_mouth).sum()),
                **ratios,
                "passed": bool(
                    quiet
                    and spoke
                    and arm.suppressed.le(base.suppressed).all()
                    and base.long_ms.sum() > 0
                    and arm.long_ms.sum() <= 0.25 * base.long_ms.sum()
                ),
            }
        )
    return pd.DataFrame(results)


def returns(track):
    """Retain edge cases in the count and repeat on pairs clear of both edges."""
    from .pause_pixels import ARMS, PANELS

    cohort(track, key=CASES, shift=OFFSETS, method=ARMS, panel=PANELS)
    out = []
    for panel, g in track.groupby("panel"):
        for tag in ("65", "80", "95"):
            obs = g.pivot(
                index=["key", "shift"], columns="method", values="return" + tag
            )
            ref = g.pivot(
                index=["key", "shift"], columns="method", values="reference" + tag
            )
            if not (
                len(obs) == 32
                and ref.nunique(axis=1).eq(1).all()
                and (ref % 1 == 0).all().all()
                and (obs % 1 == 0).all().all()
                and ref.gt(0).all().all()
                and ref.lt(16).all().all()
                and obs.ge(0).all().all()
                and obs.le(16).all().all()
            ):
                raise ValueError("Unmatched reference timing or invalid bins")
            err = (obs - ref) * 40
            valid = ~obs.isin([0, 16]).any(axis=1)
            if not valid.any():
                raise ValueError("No paired uncensored observations")
            for method in obs.columns:
                err_ms = err[method]
                out.append(
                    {
                        "panel": panel,
                        "cut": int(tag) / 1000,
                        "method": method,
                        "left": obs[method].eq(0).sum(),
                        "missing": obs[method].eq(16).sum(),
                        "early": err_ms.le(-120).sum(),
                        "late": err_ms.ge(120).sum(),
                        "abs_ms": err_ms.abs().mean(),
                        "comparable": valid.sum(),
                        "paired_ms": err_ms[valid].abs().mean(),
                    }
                )
    return pd.DataFrame(out)
