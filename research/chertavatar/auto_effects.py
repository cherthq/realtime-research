"""Exact finite-grid intervention effects for the offline 2^4 noise swap."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import read, timing

FACTORS = ("warm", "lead", "previous", "restart_onward")


def effects(d, key):
    results = []
    total = 0
    # Paired marginal changes can cancel. Report mean absolute change and
    # the orthogonal contrast share, retaining interactions separately.
    for k in range(1, 5):
        for terms in combinations(FACTORS, k):
            z = np.prod(2 * d[list(terms)] - 1, axis=1)
            beta = (d[key] * z).groupby([d.portrait, d["shift"]]).mean()
            power = (beta**2).mean()
            total += power
            r = {
                "metric": key,
                "term": "*".join(terms),
                "power": power,
                "signed": 2 * beta.mean(),
            }
            if k == 1:
                others = ["portrait", "shift", *[f for f in FACTORS if f not in terms]]
                pair = d.pivot(index=others, columns=terms[0], values=key)
                delta = (pair[1] - pair[0]).abs()
                r.update(avg=delta.mean(), changed=(delta > 0).mean(), n=len(delta))
            results.append(r)
    reference = d.groupby(["portrait", "shift"])[key].var(ddof=0).mean()
    assert np.isclose(reference, total)
    frame = pd.DataFrame(results)
    frame["share"] = 100 * frame.power / total if total else np.nan
    return frame


def run(root, job):
    raw = read(root / (job + "-sc") / "metrics.jsonl")
    folder = root / job
    done = json.loads((folder / "complete.json").read_text())
    assert done["clips"] == len(raw) == 512 and done["checked"] == 64
    rows = []
    for r in raw:
        ids = np.arange(len(r["gaps"]))
        capped = ids[(89 + r["offset"] + ids) % 25 != 24]
        metrics = timing(r, capped)
        assert metrics["missing"] == 0 and metrics["miss"] == 0
        rows.append(
            dict(
                portrait=r["portrait"],
                shift=r["shift"],
                **dict(zip(FACTORS, r["bits"], strict=True)),
                **metrics,
            )
        )
    d = pd.DataFrame(rows)
    assert len(d.groupby(["portrait", "shift"])) == 32
    for _, g in d.groupby(["portrait", "shift"]):
        assert set(map(tuple, g[list(FACTORS)].values)) == set(
            product((0, 1), repeat=4)
        )
    d.to_csv(folder / "pairs.csv", index=False)
    out = pd.concat(
        [effects(d, k) for k in ("signed", "absolute", "false_open", "excursion")]
    )
    out.to_csv(folder / "effects.csv", index=False)
    print(
        out[out.n.notna()][["metric", "term", "signed", "avg", "share", "changed"]]
        .round(3)
        .to_string(index=False)
    )
    return d, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("job")
    a = p.parse_args()
    run(a.root, a.job)
