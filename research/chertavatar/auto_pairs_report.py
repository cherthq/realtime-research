"""Check for changes in measurements after processing identical presented frames."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import KEY, read, reduce, timing


def run(folder):
    rows = read(folder.parent / (folder.name + "-sc") / "metrics.jsonl")
    assert len(rows) == 432
    for r in rows:
        t = np.arange(len(r["gaps"]))
        kept = t[(89 + r["offset"] + t) % 25 != 24]
        r["closed24"] = timing(r, kept)["false_open"]
    d = reduce(rows)
    # Join by output identity rather than scorer order.
    d = d.merge(
        pd.DataFrame(
            [
                {
                    **{k: r[k] for k in KEY},
                    "method": r["method"],
                    "closed24": r["closed24"],
                    "cost": r["ms"],
                }
                for r in rows
            ]
        ),
        on=[*KEY, "method"],
        validate="1:1",
    )
    result = []
    for (panel, label), g in d.groupby(["panel", "method"]):
        if "-" not in label:
            continue
        arm = label.split("-")[0]
        base = d[(d.method == arm) & (d.panel == panel)]
        compare = g.set_index(KEY).sort_index()
        raw = base.set_index(KEY).sort_index()
        assert raw.index.equals(compare.index)
        times = np.concatenate(compare.cost.to_list())
        paired = np.concatenate(raw.cost.to_list())
        assert np.all(times >= paired)
        shift = (compare.signed_24 - raw.signed_24).abs()
        result.append(
            {
                "panel": panel,
                "method": label,
                "n": len(raw),
                "moved": int((shift > 0).sum()),
                "max": shift.max(),
                "missing": int(shift.isna().sum()),
                "losses": int((compare.excursion_24 < 0.8 * raw.excursion_24).sum()),
                "false_delta": int((compare.closed24 - raw.closed24).sum()),
                "new_jumps": int((compare.jumps > raw.jumps).sum()),
                "cost95": np.quantile(times - paired, 0.95),
                "ratio95": np.quantile(times, 0.95) / np.quantile(paired, 0.95),
            }
        )
    out = pd.DataFrame(result)
    out.to_csv(folder / "paired.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    run(Path(sys.argv[1]))
