"""Score matched render variants against frozen references, without private media."""

import json
import sys
from pathlib import Path

import pandas as pd

from phase1 import read, reduce, summary


def prior(root):
    rows = read(root / "sweep-sc/metrics.jsonl")
    rows += read(root / "control-sc/metrics.jsonl")
    rows += read(root / "confirm-sc/metrics.jsonl")

    def key(r):
        return (
            r["portrait"],
            r["seed"],
            r["key"],
            r["shift"],
            r.get("edit"),
            r["method"],
        )

    lookup = {}
    for v in rows:
        if v["method"] not in ("joint", "middle"):
            continue
        if key(v) in lookup:
            assert lookup[key(v)]["digest"] == v["digest"]
        lookup[key(v)] = v
    return lambda r, m: lookup[key(dict(r, method=m))]


def score(root, name, partial=False):
    src = root / name
    proposed = read(root / (name + "-sc") / "metrics.jsonl")
    find = prior(root)
    rows = []
    timings = []
    joint = {}
    pilot = proposed[0]["panel"] == "pilot"
    controls = proposed
    if name == "bounded":
        # Reuse the freshly re-rendered joint controls, not their timing as paired evidence.
        controls = read(root / "taper-sc/metrics.jsonl")
    for r in controls:
        k = (r["panel"], r["portrait"], r["seed"], r["key"], r["shift"], r.get("edit"))
        if r["method"] == "joint":
            assert r["digest"] == find(r, "joint")["digest"]
            joint[k] = r
    grouped = {}
    for r in proposed:
        if r["method"] == "joint":
            continue
        k = (r["panel"], r["portrait"], r["seed"], r["key"], r["shift"], r.get("edit"))
        if k not in grouped:
            if not pilot and k not in joint:
                if partial:
                    continue
                raise RuntimeError("Missing control")
            base = joint[k] if not pilot else find(r, "joint")
            old = find(r, "middle")
            rows.extend([dict(base, panel=r["panel"]), dict(old, panel=r["panel"])])
            grouped[k] = base
        rows.append(r)
        if not pilot and r["panel"] != "edited":
            for t, (a, b, weights) in enumerate(
                zip(grouped[k]["ms"], r["ms"], r["actions"], strict=True)
            ):
                timings.append(
                    {
                        "panel": r["panel"],
                        "portrait": r["portrait"],
                        "shift": r["shift"],
                        "tick": t * 32,
                        "active": bool(weights),
                        "joint": a,
                        "candidate": b,
                    }
                )
    df = reduce(rows)
    agg = summary(df)
    print(
        agg[
            [
                "panel",
                "method",
                "n",
                "signed",
                "mae50",
                "mae95",
                "edge",
                "miss",
                "loss",
                "loss24",
                "false",
                "quiet",
                "jumps",
            ]
        ].to_string(index=False)
    )
    if not partial:
        info = json.loads((src / "complete.json").read_text())
        assert (
            len(proposed)
            == json.loads((root / (name + "-sc") / "complete.json").read_text())[
                "clips"
            ]
        )
        assert info["release"] is False
        if pilot:
            assert len(proposed) == 40 and len(grouped) == 10
            for arm in ("light", "half", "firm", "hard"):
                assert (df.method == arm).sum() == 10
        else:
            assert len(joint) == len(grouped) == 83
            assert len(proposed) == (88 if name == "bounded" else 166)
            if name == "bounded":
                assert sum(r["method"] == "joint" for r in proposed) == 5
                assert all(
                    find(r, "joint")["digest"] == r["digest"]
                    for r in proposed
                    if r["method"] == "joint"
                )
            for panel, expected in {
                "stress": 6,
                "portrait": 4,
                "seed": 4,
                "edited": 5,
            }.items():
                assert sum(k[0] == panel for k in joint) == expected
            prefix = read(src / "prefix.jsonl")
            assert len(prefix) == 5 and {p["kind"] for p in prefix} == {
                "stop",
                "restart",
                "silence",
                "speech",
                "backchannel",
            }
            assert all(
                p["cutoff"] == 39
                and p["ids"][0] == p["ids"][1]
                and p["suffix"][0] != p["suffix"][1]
                for p in prefix
            )
            all_pairs = df[df.panel == "grid"]
            for w in ["call07", "call02"]:
                assert sorted(
                    all_pairs[
                        (all_pairs.portrait == w) & (all_pairs.method == info["policy"])
                    ]["shift"]
                ) == list(range(32))
        df.to_csv(src / "pairs.csv", index=False)
        agg.to_csv(src / "summary.csv", index=False)
    if timings:
        cost = pd.DataFrame(timings)
        for tag, part in [
            ("grid", cost[cost.panel == "grid"]),
            ("updated", cost[(cost.panel == "grid") & cost.active]),
        ]:
            if part.empty:
                continue
            p = part[["joint", "candidate"]].quantile([0.5, 0.95, 1])
            print(
                tag,
                len(part),
                p.round(2).to_dict(),
                round(100 * (p.candidate.loc[0.95] / p.joint.loc[0.95] - 1), 2),
            )
        if not partial:
            cost.to_csv(src / "compute.csv", index=False)
    return df


if __name__ == "__main__":
    score(Path(sys.argv[1]), sys.argv[2])
