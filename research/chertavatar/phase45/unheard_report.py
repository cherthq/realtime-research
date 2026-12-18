"""Revisit only listening frames that can change after an interruption."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .intervals import bootstrap
from .tables import save
from .unheard import CUTS
from .unheard_read import groups


def tail(t, ms):
    """The gap is measured on [cut,640) and never across the cut boundary."""
    gap = t[np.arange(16) * 40 + 20 >= ms, 0]
    valid = gap[np.isfinite(gap)]
    return len(gap), len(valid), np.ptp(valid) if len(valid) >= 3 else np.nan


def follow(s, ref, ok, offset=16):
    y = s[offset : offset + 10, 0]
    a, b = s[offset - 1], s[offset]
    return dict(
        coverage=float(ok.mean()),
        mae=np.mean(abs(y[ok] - ref[ok])) if ok.any() else np.nan,
        open_ms=40 * int((y[ok] > 0.10).sum()),
        change=np.abs(np.diff(y))[ok[1:] & ok[:-1]].sum(),
        mouth=abs(b[0] - a[0]),
        head=np.linalg.norm(b[1:3] - a[1:3]) / a[3] if a[3] > 0 else np.nan,
    )


def read(root, src, result):
    folder = root / result
    meta = json.loads((folder / "complete.json").read_text())
    t = pd.read_csv(folder / "tracks.csv")
    by = dict(groups(root / src))
    required = len(by) * 11 * 32 * 2
    if meta != {"source": src, "rows": len(t)} or len(t) != required:
        raise ValueError("Lost tracks")
    records = {}
    for key, q in t.groupby(["id", "mirror", "method", "cut"]):
        if not np.array_equal(q.tick, np.arange(32)):
            raise ValueError("Incomplete or duplicate movie")
        records[key] = q[["gape", "cx", "cy", "size"]].to_numpy(float)
    rows = []
    for name, sets in by.items():
        for mirror in (0, 1):
            for ms in CUTS:
                val = {
                    k: records[name, mirror, k, n]
                    for k, n in [
                        ("full", 0),
                        ("silent", 0),
                        ("heard", ms),
                        ("pcm", ms),
                        ("recode", ms),
                    ]
                }
                # Never let a tracking failure in one treatment alter only its denominator.
                live = ("full", "pcm", "recode")
                ref = val["heard"][16:26, 0]
                ok = np.isfinite(
                    np.stack([val[k][16:26, 0] for k in live] + [ref])
                ).all(axis=0)
                for mode, w in val.items():
                    metrics = sets[mode, 0 if mode in ("full", "silent") else ms]
                    n, tracked, span = tail(w[:16], ms)
                    obs = (
                        follow(w, ref, ok)
                        if mode != "silent"
                        else follow(w, ref, ok & np.isfinite(w[16:26, 0]))
                    )
                    rows.append(
                        dict(
                            id=name,
                            portrait=name.split("-")[0],
                            cut=ms,
                            mirror=mirror,
                            mode=mode,
                            stale=n,
                            tracked=tracked,
                            span=span,
                            excursion=int(span >= 0.04)
                            if np.isfinite(span)
                            else np.nan,
                            repair=metrics["repair"],
                            total=metrics["total"],
                            new_miss=int(
                                metrics["total"] > 640 >= sets["full", 0]["total"]
                            ),
                            **obs,
                        )
                    )
    return pd.DataFrame(rows)


def comparison(data):
    metrics = ("mae", "open_ms", "change", "mouth", "head")
    for view in [0, 1]:
        t = data[data.mirror == view]
        base = t[t["mode"] == "full"].groupby("portrait")[list(metrics)].mean()
        for mode in ("pcm", "recode"):
            arm = t[t["mode"] == mode]
            alt = arm.groupby("portrait")[list(metrics)].mean()
            if (
                not alt.index.equals(base.index)
                or not np.isfinite(alt).all().all()
                or not np.isfinite(base).all().all()
            ):
                raise ValueError("No usable observations for a portrait")
            for metric in metrics:
                ratio = metric != "open_ms"
                if ratio and (base[metric] <= 0).any():
                    raise ValueError("No ratio for zero control")
                diff = (
                    alt[metric] / base[metric] if ratio else alt[metric] - base[metric]
                )
                if len(diff) == 1:
                    med, lo, hi = diff.to_list(), [None], [None]
                else:
                    med, lo, hi = bootstrap(diff.to_numpy()[:, None])
                yield dict(
                    mirror=view,
                    trial=mode,
                    metric=metric,
                    n=len(diff),
                    a=base[metric].median(),
                    b=alt[metric].median(),
                    effect="ratio" if ratio else "delta",
                    paired=med[0],
                    low=lo[0],
                    high=hi[0],
                    minimum=arm.groupby("portrait").coverage.mean().min(),
                    new_miss=arm.new_miss.sum(),
                    repair_ms=arm.repair.median(),
                    packet_p95=arm.total.quantile(0.95),
                )


def trajectory(t):
    """Framewise means include only the verified 8 x 8 x 3 matched cases."""
    cols = ["id", "mirror", "tick"]
    x = t.pivot(index=cols, columns=["method", "cut"], values="gape")
    if (
        len(x) != 64 * 2 * 32
        or x.index.get_level_values(0).nunique() != 64
        or set(x.index.get_level_values("mirror")) != {0, 1}
        or set(x.index.get_level_values("tick")) != set(range(32))
    ):
        raise ValueError("Incomplete transfer inputs")
    rows = []
    for method in ("full", "pcm", "recode"):
        for cut in CUTS:
            q = x[method, 0 if method == "full" else cut]
            if not np.isfinite(q).all() or not np.isfinite(x["heard", cut]).all():
                raise ValueError("Missing position observation")
            if not q.loc[(slice(None), slice(None), slice(0, 15))].equals(
                x["full", 0].loc[(slice(None), slice(None), slice(0, 15))]
            ):
                raise ValueError("Altered previous picture")
            y = (
                (q - x["heard", cut])
                .abs()
                .groupby(["mirror", "tick"])
                .mean()
                .rename("error")
            )
            rows.append(y.reset_index().assign(method=method, cut=cut))
    return pd.concat(rows, ignore_index=True)


def decision(score):
    results = {}
    for name, df in score.groupby("trial"):
        avg = df.pivot(index="mirror", columns="metric", values="paired")
        high = df[df.metric.eq("mae")].high
        results[name] = bool(
            len(df) == 10
            and df.n.eq(8).all()
            and df.minimum.min() >= 0.95
            and high.notna().all()
            and high.max() < 1
            and avg.mae.max() <= 0.9
            and df.new_miss.max() == 0
            and avg.open_ms.max() <= 40
            and avg.mouth.max() <= 1.15
            and avg["head"].max() <= 1.15
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("conditions", nargs="+")
    a = p.parse_args()
    scores = []
    records = []
    rates = []
    for duo in a.conditions:
        name, reader = duo.split(":")
        cohort = json.loads((a.root / name / "protocol.json").read_text())["split"]
        data = read(a.root, name, reader)
        score = pd.DataFrame(comparison(data))
        s = data[data["mode"].isin(["silent", "full", "heard"])].pivot(
            index=["id", "cut", "mode"], columns="mirror", values="excursion"
        )
        hit = s.min(axis=1, skipna=False)
        cover = hit.groupby("mode").agg(["size", "count", "sum"])
        print(cohort, decision(score))
        print(cover)
        print(score[score.metric.eq("mae")].round(5).to_string(index=False))
        if cohort == "transfer":
            t = trajectory(pd.read_csv(a.root / reader / "tracks.csv"))
            save(a.dest / "unheard_time.csv", t)
        if cohort != "pilot":
            for key in ("low", "high"):
                score[key] = pd.to_numeric(score[key]).astype(float)
            scores.append(score.assign(cohort=cohort))
            records.append(data.assign(cohort=cohort))
            rates.append(cover.reset_index().assign(cohort=cohort))
    if scores:
        save(a.dest / "unheard.csv", pd.concat(scores))
        save(a.dest / "unheard_details.csv", pd.concat(records))
        save(a.dest / "unheard_tails.csv", pd.concat(rates))


if __name__ == "__main__":
    main()
