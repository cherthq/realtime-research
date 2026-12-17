"""Compare drift only over complete 614.4-second replays with matched clocks."""

import argparse
import json
from pathlib import Path

import pandas as pd

from phase1 import read
from scale_report import cycles


def analyze(root, job):
    base = root / job
    meta = json.loads((base / "protocol.json").read_text())
    done = json.loads((base / "complete.json").read_text())
    assert done["arms"] == meta["arms"] and meta["n"] == done["n"] == 480
    events = pd.DataFrame(read(base / "blocks.jsonl"))
    assert len(events) == 480 * len(done["arms"])
    tracks = []
    for arm in done["arms"]:
        folder = root / (job + "-" + arm)
        end = json.loads((folder / "complete.json").read_text())
        assert end == {"arm": arm, "seed": meta["seed"], "n": 480}
        d = cycles(read(folder / "tracks.jsonl"))
        trace = events.loc[events.arm == arm]
        assert trace.i.to_list() == list(range(480)) and trace.passes.eq(1).all()
        d["arm"] = arm
        d["seed"] = meta["seed"]
        d["ms95"] = trace.ms.quantile(0.95)
        d["deadline"] = (trace.ms >= 1280).sum()
        tracks.append(d)
    df = pd.concat(tracks, ignore_index=True)
    df.to_csv(base / "cycles.csv", index=False)
    vals = []
    for arm, g in df.groupby("arm"):
        quiet = g[g.cycle.between(40, 49)]
        active = g[(g.cycle > 0) & ~g.cycle.between(40, 49)]
        row = {
            "arm": arm,
            "valid": g.valid.sum(),
            "quiet": quiet.opened.sum(),
            "p95": g.ms95.iloc[0],
            "late": g.deadline.iloc[0],
        }
        for key in ("luma", "rgb", "chroma"):
            row[key] = g[key].abs().max()
            row[key + "95"] = g[key].abs().quantile(0.95)
        for key in ("head", "torso", "corr", "edge"):
            row[key] = active[key].median()
        row["final"] = g["corr"].iloc[-9:].median()
        vals.append(row)
    table = pd.DataFrame(vals)
    table.to_csv(base / "stability.csv", index=False)
    print(meta["seed"], done["checked"])
    print(table.round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("job")
    a = p.parse_args()
    analyze(a.root, a.job)
