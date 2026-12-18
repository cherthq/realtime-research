"""Pair the same scheduled utterances without treating frames as calls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, tables
from .checks import require
from .word_clock import ERR

MAIN = ("sewhole", "sesplit", "sefew", "seguard")
EXTRA = {
    "selagone": "sesplit",
    "selagtwo": "sesplit",
    "sefixed": "sewhole",
    "sewaist": "sewhole",
    "selayout": "seguard",
    "seoffset": "seguard",
}
KEYS = ["key", "clip", "start", "stop"]


def roster(z):
    return z.pivot(index=KEYS, columns="job", values="status")


def observations(z):
    grid = roster(z)
    require(
        len(grid) == 80
        and grid.notna().all().all()
        and set(z.key) == set(range(61, 81))
        and z.status.isin({"ok", *ERR}).all()
        and (z.stop > z.start).all(),
        "Changed schedule",
    )
    z = z.copy()
    ok = z.status == "ok"
    x = z.loc[ok]
    require(
        x.windows.ge(8).all()
        and z.loc[~ok, "windows"].eq(0).all()
        and (x[["early", "late", "lag_ms"]].isin(range(-240, 241, 40))).all().all()
        and np.isfinite(x[["distance", "separation", "best", "wrong"]]).all().all()
        and (x.best <= x.distance).all()
        and x.separation.ge(0).all()
        and x.groupby(KEYS).windows.nunique().eq(1).all()
        and z.loc[
            ~ok, ["early", "late", "lag_ms", "distance", "separation", "best", "wrong"]
        ]
        .isna()
        .all()
        .all(),
        "Wrong metric support",
    )
    z["abs_lag"] = z.lag_ms.abs()
    z["span"] = z.late - z.early
    z["gain"] = z.wrong - z.distance
    return z


def summary(z):
    for job, g in z.groupby("job"):
        f = g[g.status == "ok"]
        measured = len(f)
        fraction = f.span.between(200, 280).mean()
        yield dict(
            job=job,
            scheduled=len(g),
            scored=measured,
            subjects=f.key.nunique(),
            low_track=sum(g.status == "Insufficient face coverage"),
            small=sum(g.status == "Face too small"),
            low_voice=sum(g.status == "Insufficient voiced support"),
            lag50=f.lag_ms.median(),
            abs_mean=f.abs_lag.mean(),
            abs50=f.abs_lag.median(),
            within40=f.abs_lag.le(40).mean(),
            span=f.span.median(),
            close=fraction,
            gain=f.gain.median(),
            matched=f.distance.mean(),
            calibrated=bool(
                measured >= len(g) * 2 / 3
                and f.span.median() == 240
                and fraction >= 0.75
                and f.gain.median() > 0
            ),
        )


def pair(z, arms, base, test, panel):
    support = roster(z)[list(arms)]
    ix = support.index[support.eq("ok").all(axis=1)]
    for metric in ("lag_ms", "abs_lag", "distance", "gain", "separation"):
        scored = z.pivot(index=KEYS, columns="job", values=metric).loc[ix]
        effect = (scored[test] - scored[base]).groupby("key").median()
        if len(effect) < 2:
            result = [np.nan] * 3
        else:
            result = [r[0] for r in intervals.bootstrap(effect.to_numpy()[:, None])]
        yield dict(
            panel=panel,
            base=base,
            test=test,
            clips=len(scored),
            cases=len(effect),
            metric=metric,
            estimate=result[0],
            lower=result[1],
            upper=result[2],
            larger=sum(effect > 0),
            tied=sum(effect == 0),
            smaller=sum(effect < 0),
        )


def compare(z):
    for name in MAIN[1:]:
        yield from pair(z, MAIN, MAIN[0], name, "main")
    for name, base in EXTRA.items():
        if name in set(z.job):
            yield from pair(z, [base, name], base, name, "supplement")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    tables_in = []
    for job in a.jobs:
        path = a.root / job
        info = json.loads((path / "complete.json").read_text())
        d = pd.read_csv(path / "words.csv")
        expected = json.loads((a.root / info["job"] / "protocol.json").read_text())
        ref = [
            (int(item["key"]), i, start, stop)
            for item in expected["roster"]
            for i, (start, stop) in enumerate(item["spans"])
        ]
        require(
            len(d) == info["clips"] == 80
            and info["scored"] == sum(d.status == "ok")
            and d.job.eq(info["job"]).all()
            and ref == list(d[KEYS].itertuples(index=False, name=None)),
            "Wrong source",
        )
        tables_in.append(d)
    z = observations(pd.concat(tables_in, ignore_index=True))
    if not set(MAIN) <= set(z.job) or set(z.job) - set(MAIN) - set(EXTRA):
        raise ValueError("Supply all four main conditions")
    h = pd.DataFrame(summary(z))
    c = pd.DataFrame(compare(z))
    tables.save(a.out / "word_intervals.csv", z)
    tables.save(a.out / "word_clock.csv", h)
    tables.save(a.out / "word_pairs.csv", c)
    print(h.round(3).to_string(index=False))
    print(c[c.metric == "abs_lag"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
