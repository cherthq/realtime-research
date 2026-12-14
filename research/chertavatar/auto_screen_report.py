"""Paired exposure and consecutive-frame variation. Static scene only."""

import sys
from pathlib import Path

import pandas as pd


def analyze(folder):
    df = pd.read_csv(folder / "screen.csv")
    out = []
    for name, g in df.groupby("label"):
        hz = 6.25 if len(g) == 3840 else 24
        assert g.k.is_monotonic_increasing and g.k.is_unique
        if hz == 24:
            assert g.k.max() >= 15358 and len(g) in (14745, 14746)
        values = {
            "label": name,
            "hz": hz,
            "skipped": g.extreme.sum(),
            "ms95": g.ms.quantile(0.95),
        }
        for prefix in ("", "post_"):
            for key in ("mean", "wall", "lamp"):
                col = g[prefix + key]
                cycle = g.k // (40 if hz == 6.25 else 160)
                assert cycle.nunique() == 96
                center = col[cycle.between(1, 9)].median()
                values[prefix + key] = (
                    (col.groupby(cycle).median() - center).abs().max()
                )
                if key == "mean":
                    diff = col.diff().abs()
                    values[prefix + "jitter"] = diff.quantile(0.99)
                    values[prefix + "peak"] = diff.max()
        out.append(values)
    result = pd.DataFrame(out)
    print(result.round(2).to_string(index=False))
    result.to_csv(folder / "summary.csv", index=False)
    return result


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
