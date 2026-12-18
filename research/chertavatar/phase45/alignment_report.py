"""Estimate shifts over matched public clips and separately over private H.264 replay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import band_report, contrast, intervals, tables, word_report
from .checks import require
from .external import SHIFTS
from .external_report import audit
from .posture import LAGS


ARMS = ("sesplit", "selagone", "selagtwo")
MODELS = {
    "control": "mixsplit:fast",
    "split": "timecheck:plain",
    "lagone": "timecheck:delay1",
    "lagtwo": "timecheck:delay2",
}


def local(z):
    """Four windows and the whole run are separate endpoints. Use trajectory as a cluster."""
    require(
        len(z) == 8 * 3 * 5 * 4
        and set(z.key) == set(intervals.TRANSFER)
        and set(z.injected) == {-120, 0, 120, 2920}
        and set(z.arm) == set(list(MODELS.values())[1:])
        and set(z.section) == {"all", "voice1", "voice2", "voice3", "voice4"}
        and z.windows.gt(0).all()
        and np.isfinite(z[["lag_ms", "distance", "separation"]]).all().all(),
        "Missing timing control",
    )
    index = ["key", "arm", "section"]
    raw = z.pivot(index=index, columns="injected", values="lag_ms")
    distances = z.pivot(index=index, columns="injected", values="distance")
    require(not raw.isna().any().any(), "Missing clock")
    r = raw[0].to_frame("lag_ms")
    r["span"] = raw[120] - raw[-120]
    r["distance"] = distances[0]
    r["gain"] = distances[2920] - distances[0]
    r["abs_lag"] = r.lag_ms.abs()
    r = r.reset_index()
    r["method"] = r.arm.map({v: k for k, v in MODELS.items()})
    return r.drop(columns="arm")


def one(d, name, method, window):
    sub = d[(d.method == method) & window]
    return dict(
        panel=name,
        method=method,
        n=len(sub),
        lag=sub.lag_ms.median(),
        absolute=sub.abs_lag.median(),
        span=sub.span.median(),
        close=sub.span.between(200, 280).mean(),
        gain=sub.gain.median(),
        matched=sub.distance.mean(),
    )


def pooled(d):
    for name, m in [("voices", d.section != "all"), ("entire", d.section == "all")]:
        for method in ("split", *SHIFTS):
            yield one(d, name, method, m)
        pair = d[m].pivot(index=["key", "section"], columns="method")
        for method in SHIFTS:
            for metric in ("lag_ms", "abs_lag", "distance"):
                x = pair[metric][method] - pair[metric]["split"]
                y = x.groupby("key").median().to_numpy()
                value, lo, hi = [r[0] for r in intervals.bootstrap(y[:, None])]
                yield dict(
                    panel=name,
                    method=method,
                    metric=metric,
                    estimate=value,
                    lower=lo,
                    upper=hi,
                    larger=sum(y > 0),
                    tied=sum(y == 0),
                    smaller=sum(y < 0),
                )


def effects(d):
    rows = pd.DataFrame(pooled(d))
    summary = rows[rows.metric.isna()].dropna(axis=1, how="all")
    estimates = rows[rows.metric.notna()].dropna(axis=1, how="all")
    return summary, estimates


def triple(w):
    for name in ARMS[1:]:
        yield from word_report.pair(w, ARMS, ARMS[0], name, "joint")


def quality(cases, motion):
    flags = ["late", "dark_ticks", "black_ticks", "frozen", "jump_ticks"]
    base = cases[cases.method == "split"].set_index("key")
    require(len(base) == 20 and base.index.is_unique, "Wrong cohort")
    for name in SHIFTS:
        test = cases[cases.method == name].set_index("key")
        require(base.index.equals(test.index), "Missing case")
        d = {k: int((test[k] - base[k]).sum()) for k in flags}
        d["method"] = name
        d["misses"] = int(test.late.sum())
        d["musiq"] = (test.musiq - base.musiq).median()
        d["coverage"] = (test.coverage - base.coverage).median()
        d["seen"] = int((test.seen - base.seen).sum())
        d["clear"] = int((test.clear - base.clear).sum())
        for k in LAGS:
            m = motion[(motion.method == name) & (motion.lag == k)]
            require(len(m) == 20 and set(m.key) == set(base.index), "Missing motion")
            ratio = pd.to_numeric(m.ratio.replace("", np.nan)).dropna()
            d[f"count{k}"] = len(ratio)
            d[f"ratio{k}"] = ratio.median()
        yield d


def calibrated(df):
    return bool(
        df.span.eq(240).all() and df.close.ge(0.75).all() and df.gain.gt(0).all()
    )


def qualifies(effect):
    lag = effect[effect.metric == "abs_lag"]
    dist = effect[effect.metric == "distance"]
    return bool(
        len(lag) == len(dist) == 2
        and lag.estimate.le(-20).all()
        and lag.upper.le(0).all()
        and dist.estimate.le(0).all()
    )


def decision(q, wc, wp, ls, lp):
    w = wc.set_index("job")
    for row in q.itertuples():
        name = row.method
        job = "se" + name
        main = [job, "sesplit"]
        priv = ls[ls.method.isin([name, "split"])]
        paired = wp[wp.test == job]
        public = (
            w.loc[main, "calibrated"].all()
            and w.loc[job, "scored"] >= w.loc["sesplit", "scored"]
            and set(paired.panel) == {"joint", "supplement"}
            and qualifies(paired)
        )
        private = (
            len(priv) == 4 and calibrated(priv) and qualifies(lp[lp.method == name])
        )
        visuals = (
            max(row.dark_ticks, row.black_ticks, row.frozen, row.misses) <= 0
            and row.musiq > -1
            and all(
                getattr(row, f"count{k}") >= 10
                and 0.95 <= getattr(row, f"ratio{k}") <= 1.15
                for k in LAGS
            )
        )
        yield dict(
            method=name,
            public=public,
            private=private,
            visuals=visuals,
            eligible=public and private and visuals,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root, out = args.root, args.out
    state = pd.DataFrame(contrast.states(root, MODELS))
    require(
        state.steps.eq(4).all()
        and state.n.eq(192).all()
        and state.cue.eq(192).all()
        and state.rgb.iloc[1] == state.state.iloc[1] == 192
        and state.rgb.iloc[2:].lt(192).all(),
        "Reference or timeline mismatch",
    )
    jobs = ("sewhole", *ARMS)
    frames = audit(root, jobs)
    cases = pd.concat([frames[k] for k in ("split", *SHIFTS)]).reset_index()
    movement = pd.DataFrame(band_report.motion(root, jobs, frames, SHIFTS))
    visuals = pd.DataFrame(quality(cases, movement))
    raw = pd.read_csv(root / "synccheck" / "alignment.csv")
    private = local(raw)
    ls, lp = effects(private)
    w = word_report.observations(pd.read_csv(out / "word_intervals.csv"))
    wp = pd.DataFrame(triple(w))
    complete = pd.concat([wp, pd.DataFrame(word_report.compare(w))])
    vote = pd.DataFrame(
        decision(visuals, pd.DataFrame(word_report.summary(w)), complete, ls, lp)
    )
    for name, data in [
        ("matches", state),
        ("cases", cases[cases.method != "split"]),
        ("movements", movement),
        ("visuals", visuals),
        ("raw", raw),
        ("local", ls),
        ("effects", lp),
        ("joint", wp),
        ("decision", vote),
    ]:
        tables.save(out / f"offset_{name}.csv", data)
    for frame in (visuals, wp[wp.metric == "abs_lag"], ls, lp, vote):
        print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
