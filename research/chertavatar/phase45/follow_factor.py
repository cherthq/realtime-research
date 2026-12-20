"""Descriptive state vs future noise effects in the selected 4 by 4 grid."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .follow_tracks import PEOPLE, SEEDS, measure, rows, scales


def variation(a):
    """Balanced finite-grid sums of squares, with a separate interaction."""
    x = np.asarray(a, dtype=float)
    if x.shape != (4, 4) or not np.isfinite(x).all():
        raise ValueError("Require a fully paired 4 by 4 grid")
    v = x - x.mean()
    first = v.mean(1, keepdims=True)
    second = v.mean(0, keepdims=True)
    residual = v - first - second
    total = (v**2).mean()
    part = np.array([(s**2).mean() for s in (first, second, residual)])
    if not np.isclose(part.sum(), total, atol=1e-12):
        raise ValueError("Unbalanced partition")
    return {
        "spread": x.std(),
        "mean": x.mean(),
        "state_share": part[0] / total if total else None,
        "noise_share": part[1] / total if total else None,
        "interaction": part[2] / total if total else None,
    }


def run(archive, root):
    controls = {
        (q["portrait"], q["seed"]): q
        for q in rows(root / "forks01" / "clips.jsonl")
        if not q["past"] and not q["future"]
    }
    data = rows(root / "cross01" / "clips.jsonl")
    reference = scales(archive)
    tracks = pd.read_csv(root / "crossface01" / "tracks.csv")
    if (
        len(data) != 64
        or len(tracks) != 64 * 192
        or set(tracks.name) != {q["name"] for q in data}
    ):
        raise ValueError("Incomplete silent cross")
    for q in data:
        k, h, s = q["portrait"], q["past"], q["seed"]
        control = controls[k, h]
        expected = control["start"].copy()
        expected[2] = controls[k, s]["start"][2]
        if not q["start"] == expected or (
            h == s and any(q[c] != control[c] for c in ["sha", "end"])
        ):
            raise ValueError("Changed more than the random stream or failed diagonal")
        for m in [0, 1]:
            t = tracks[(tracks.name == q["name"]) & (tracks.flip == m)]
            r, _ = measure(t, q, reference[k, m], m)
            yield {**r, "state_seed": h, "draw_seed": s}


def contrasts(panel):
    for k in PEOPLE:
        for m in [0, 1]:
            z = panel[(panel.portrait == k) & (panel.mirror == m)]
            for field in ["g0_320", "g96_320", "open96", "reopen96", "low", "head96"]:
                a = z.pivot(index="state_seed", columns="draw_seed", values=field)
                yield dict(
                    portrait=k,
                    mirror=m,
                    metric=field,
                    **variation(a.loc[list(SEEDS), list(SEEDS)].to_numpy()),
                )


def main():
    p = argparse.ArgumentParser()
    for key in ["archive", "root", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    panel = pd.DataFrame(run(a.archive, a.root))
    result = pd.DataFrame(contrasts(panel))
    panel.drop(columns=["past", "future", "seed"]).to_csv(
        a.out / "cross.csv", index=False, float_format="%.13g"
    )
    result.to_csv(a.out / "variation.csv", index=False, float_format="%.8f")
    print(result.query("metric=='g96_320'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
