"""Evaluate row dispatch on the fixed shapes, preserving every measured batch."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import tables
from .checks import require


def analysis(data):
    d = data.copy()
    layout = set()
    for n in (16, 32, 96, 384, 768, 600, 1200, 3000, 3600):
        for dim in (2048, 4096):
            for h in [16, 32] if dim == 2048 else [64]:
                layout.update(
                    ("rotate", n, dim, k + str(h)) for k in ("normal", "swapped")
                )
            layout.update(("scale", n, dim, k) for k in ("residual", "bias"))
    keys = ["task", "rows", "width", "layout"]
    cells = d[keys + ["site"]].drop_duplicates()
    require(
        cells.site.is_unique
        and set(cells[keys].itertuples(index=False, name=None)) == layout
        and len(cells) == len(layout)
        and d.us.gt(0).all()
        and np.isfinite(d.us).all(),
        "Incomplete cells",
    )
    result = []
    for task, modes in (("rotate", [0, 2, 4, 8]), ("scale", [0, 1])):
        w = d[d.task == task]
        m = w.pivot(index=["site", "rep"], columns="mode", values="us")
        require(
            sorted(m.columns) == modes
            and not m.isna().any().any()
            and set(w.rep) == set(range(12))
            and len(m) == w.site.nunique() * 12
            and set(w.turn) == set(range(len(modes)))
            and not w.duplicated(["site", "rep", "turn"]).any(),
            "Unpaired data",
        )
        grid = m.groupby(level=0).median()
        valid = w.loc[w.rows.isin([600, 1200, 3000, 3600]), "site"].unique()
        total = grid.loc[valid].sum()
        selected = min(modes, key=lambda c: (total[c], c))
        if total[0] < total[selected] * 1.08:
            selected = 0
        for x in modes:
            result.append(
                dict(
                    task=task,
                    mode=x,
                    sites=len(grid),
                    active=len(valid),
                    rounds=12,
                    measured_us=total[x],
                    ratio=total[0] / total[x],
                    faster=int((grid.loc[valid, x] < grid.loc[valid, 0]).sum()),
                    chosen=x == selected,
                )
            )
    return pd.DataFrame(result)


def evaluate(packets):
    d = packets.copy()
    reference = d[d.arm == "rgb640"]
    require(len(reference) == 24, "Missing development control")
    for arm, t in d.groupby("arm"):
        n = 192 if t.group.iloc[0] == "transfer" else 24
        key = "pacebank" if n == 192 else "rgb640"
        ref = d[d.arm == key]
        require(
            t.group.nunique() == 1
            and set(zip(t.portrait, t.i)) == set(zip(ref.portrait, ref.i))
            and len(t) == n
            and not t.duplicated(["portrait", "i"]).any()
            and t["equal"].all()
            and t[["front", "back", "total"]].gt(0).all().all(),
            "Incomplete block pairs",
        )
        late = int(t[["front", "back"]].gt(640).sum().sum())
        gain = ref.front.median() - t.front.median()
        tail = ref.front.quantile(0.95) - t.front.quantile(0.95)
        slack = 640 - t[["front", "back"]].max().max()
        keep = late == 0 and gain >= 3
        if n == 192:
            keep = (
                keep and tail >= 3 and slack >= 640 - ref[["front", "back"]].max().max()
            )
        yield dict(
            arm=arm,
            reference=key,
            n=n,
            exact=t.equal.sum(),
            late=late,
            front=t.front.median(),
            p95=t.front.quantile(0.95),
            rear95=t.back.quantile(0.95),
            slack=slack,
            service=t.total.median(),
            gain=gain,
            p95gain=tail,
            passed=bool(keep),
        )


def packets(root, job, ref, selected):
    path = root / job
    cfg = json.loads((path / "protocol.json").read_text())
    base = json.loads((root / ref / "protocol.json").read_text())
    # The original unpaced screen predates the optional metronome flag.
    # Treat an omitted flag as False only on traces with no release times.
    for setting, folder in [(cfg, path), (base, root / ref)]:
        if "metronome" not in setting:
            require(
                ref == "rgb640"
                and not any(
                    "wakeup" in row for row in tables.lines(folder / "blocks.jsonl")
                ),
                "Missing clock mode on paced data",
            )
            setting["metronome"] = False
    require(cfg == base, "Mismatched input")
    if job != ref:
        used = json.loads((path / "rowpack.json").read_text())
        modes = selected[selected.chosen].set_index("task")["mode"]
        require(
            (used["pack"], used["rows"]) == (modes.rotate, modes.scale),
            "Different packing",
        )
    initial = tables.lines(path / "guards.jsonl")
    require(initial == tables.lines(root / ref / "guards.jsonl"), "Changed opening")
    spec = json.loads((path / "complete.json").read_text())
    registry = {
        (r["portrait"], r["i"]): (r["state"], r["sha"])
        for r in tables.lines(root / ref / "blocks.jsonl")
    }
    require(
        spec["samples"] == len(registry) and spec["eager"] == 0, "Dataset incomplete"
    )
    for r in tables.lines(path / "blocks.jsonl"):
        p, i = r["portrait"], r["i"]
        w = r.get("wakeup", (0.0, 0.0))
        yield dict(
            group="transfer" if ref == "pacebank" else "screen",
            arm=job,
            portrait=p,
            i=i,
            equal=registry[p, i] == (r["state"], r["sha"]),
            front=r["front"] + w[0],
            back=r["back"] + w[1],
            total=r["ms"],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("job")
    p.add_argument("--screen")
    p.add_argument("--transfer")
    a = p.parse_args()
    meta = json.loads((a.root / a.job / "complete.json").read_text())
    require(
        meta["verified"]
        and meta["shapes"] == 90
        and meta["n"] == 8
        and not any(meta["delta"].values()),
        "Rounding gate",
    )
    d = pd.DataFrame(tables.lines(a.root / a.job / "primitive.jsonl"))
    result = analysis(d)
    tables.save(a.out / "pack_rounds.csv", d)
    tables.save(a.out / "pack_decision.csv", result)
    print(result.round(3).to_string(index=False))
    if a.screen:
        rows = []
        for ref, trial in (("rgb640", a.screen), ("pacebank", a.transfer)):
            if trial:
                for job in (ref, trial):
                    rows.extend(packets(a.root, job, ref, result))
        clocks = pd.DataFrame(rows)
        report = pd.DataFrame(evaluate(clocks))
        tables.save(a.out / "pack_packets.csv", clocks)
        tables.save(a.out / "pack_clock.csv", report)
        print(report.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
