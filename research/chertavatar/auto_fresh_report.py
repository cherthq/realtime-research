"""Analyze a prospective replay even when there was no reason to fork."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phase1 import read


def analyze(src):
    meta = json.loads((src / "complete.json").read_text())
    blocks = pd.DataFrame(read(src / "blocks.jsonl"))
    base = blocks[blocks.arm == "control"]
    assert base.i.tolist() == list(range(260)) and len(blocks) == 260 + meta["extra"]
    extra = blocks[blocks.arm == "early"]
    cut = meta["first"]
    output = []
    for label, rows in [
        ("joint", base),
        ("early", pd.concat([base[base.i <= cut], extra]) if cut is not None else base),
    ]:
        assert rows.i.tolist() == list(range(260))
        quiet = rows[rows.i.between(200, 249)]
        v = np.concatenate(quiet.luma.to_list())
        y = v[(89 + np.arange(len(v))) % 25 != 24]
        output.append(
            {
                "arm": label,
                "first": cut,
                "under32": int((y < 32).sum()),
                "under64": int((y < 64).sum()),
                "min": float(y.min()),
                "p95": rows.ms.quantile(0.95),
                "over": int((rows.ms >= 1280).sum()),
                "alerts": int(quiet.alarm.sum()),
            }
        )
    print(meta)
    summary = pd.DataFrame(output)
    summary.to_csv(src / "summary.csv", index=False)
    print(summary.round(2).to_string(index=False))
    return summary


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
