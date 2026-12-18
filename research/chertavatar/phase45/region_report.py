"""Summarize shared-time face and whole-image colour diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .comparison import visible
from .intervals import bootstrap
from .tables import save

FIELDS = ["light", "pale", "hot", "spread"]


def pairs(t, profile, comparisons):
    if t.duplicated(["job", "key", "t"]).any() or not t.ok.isin([1, 0]).all():
        raise ValueError("Invalid face readings")
    expected = {int(item["key"]): item["frames"] for item in profile["roster"]}
    if set(t.key) != set(expected) or len(expected) != 20:
        raise ValueError("Need the complete public workload")
    for key, g in t.groupby("key"):
        grid = visible(expected[key])
        times = grid[grid % 4 == 0]
        for job in t.job.unique():
            rows = g[g.job == job]
            if not np.array_equal(rows.t, times):
                raise ValueError("Changed support")
            ok = rows.ok.eq(1)
            if (
                not np.isfinite(rows[ok][FIELDS]).all().all()
                or rows[~ok][FIELDS].notna().any().any()
            ):
                raise ValueError("Incomplete regional values")
        for u, v in comparisons:
            a, b = (g[g.job == j].set_index("t") for j in (u, v))
            valid = a.ok.eq(1) & b.ok.eq(1)
            d = dict(
                key=key,
                control=u,
                test=v,
                frames=len(a),
                first=a.ok.sum(),
                second=b.ok.sum(),
                both=valid.sum(),
                retained=int(valid.mean() >= 0.8),
            )
            if valid.any():
                for field in FIELDS:
                    x, y = (r.loc[valid, field].quantile(0.95) for r in (a, b))
                    d[field + "_a"], d[field + "_b"], d[field + "_diff"] = x, y, y - x
            yield d


def aggregate(tab):
    for (u, v), g in tab.groupby(["control", "test"]):
        sub = g[g.retained == 1]
        diffs = [f + "_diff" for f in FIELDS]
        s = bootstrap(sub[diffs].to_numpy())
        for name, (est, low, high) in zip(FIELDS, zip(*s, strict=True), strict=True):
            yield dict(
                control=u,
                test=v,
                metric=name,
                n=len(sub),
                all_cases=len(g),
                shared=g.both.sum(),
                frames=g.frames.sum(),
                paired=est,
                low=low,
                high=high,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("global_job")
    ap.add_argument("regions")
    ap.add_argument(
        "--study", choices=["external", "band", "camera", "joint"], default="external"
    )
    a = ap.parse_args()
    comparisons = {
        "external": [
            ("sesplit", "seguard"),
            ("sewhole", "sesplit"),
            ("sesplit", "sefew"),
        ],
        "band": [
            ("seguard", "selayout"),
            ("sesplit", "selayout"),
            ("seoffset", "selayout"),
        ],
        "joint": [("sesplit", "seguardlag"), ("seguard", "seguardlag")],
        "camera": [("sewhole", "sefixed"), ("sewaist", "sefixed")],
    }[a.study]
    jobs = {s for pair in comparisons for s in pair}
    src = a.root / a.regions
    meta = json.loads((src / "complete.json").read_text())
    t = pd.read_csv(src / "regions.csv")
    src_global = a.root / a.global_job
    global_areas = pd.read_csv(src_global / "appearance.csv")
    roster = json.loads((a.root / "sesplit" / "protocol.json").read_text())
    if not (
        len(t) == meta["n"]
        and set(meta["jobs"]) == set(t.job) == jobs
        and len(global_areas)
        == json.loads((src_global / "complete.json").read_text())["rows"]
        == 20 * len(jobs)
    ):
        raise ValueError("Mismatched inputs")
    sizes = t.groupby(["job", "key"]).size()
    if (
        not global_areas.set_index(["job", "key"])
        .samples.sort_index()
        .equals(sizes.sort_index())
    ):
        raise ValueError("Mismatched global observer")
    tab = pd.DataFrame(pairs(t, roster, comparisons))
    diff = pd.DataFrame(aggregate(tab))
    save(a.out / f"{a.study}_color.csv", global_areas)
    save(a.out / f"{a.study}_face.csv", tab)
    save(a.out / f"{a.study}_highlights.csv", diff)
    print(diff.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
