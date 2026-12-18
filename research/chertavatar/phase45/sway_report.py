"""Compare the blind support ablation and the two temporal bands on both subjects."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import contrast, tables
from .checks import require
from .design import DEVELOPMENT
from .sway import ELIGIBLE, SWAY


def matches(root, job):
    cfg = json.loads((root / job / "protocol.json").read_text())
    prior = root / "rawfour01"
    raw = json.loads((prior / "protocol.json").read_text())
    arms = ("plain", *SWAY)
    require(
        cfg["steps"] == raw["steps"] == 4
        and cfg["seed"] == raw["seed"] == 921401
        and not cfg["mixed"]
        and cfg["pcm"] == raw["pcm"]
        and cfg["portraits"].split(",") == list(DEVELOPMENT)
        and set(cfg["arms"]) == set(SWAY),
        "Wrong decoder experiment",
    )
    ref = {
        (r["portrait"], r["i"]): r
        for r in tables.lines(prior / "blocks.jsonl")
        if r["method"] == "fast"
    }
    rows = tables.lines(root / job / "blocks.jsonl")
    counts = json.loads((root / job / "complete.json").read_text())
    require(
        len(rows) == counts["samples"] == 48 * len(arms) and counts["exact"] == 48,
        "Incomplete",
    )
    for arm in arms:
        x = {(r["portrait"], r["i"]): r for r in rows if r["method"] == arm}
        require(
            set(x) == {(p, i) for p in DEVELOPMENT for i in range(24)}, "Missing block"
        )
        state = sum(r["state"] == ref[k]["state"] for k, r in x.items())
        rgb = sum(r["sha"] == ref[k]["sha"] for k, r in x.items())
        require(
            state == 48 and ((rgb == 48) == (arm in ("plain", "identity"))),
            "Invalid control",
        )
        yield dict(arm="r" + arm, blocks=len(x), state=state, rgb=rgb)


def rank(d):
    rows = []
    require(set(d.arm) == {"rplain", *("r" + k for k in SWAY)}, "Missing arm")
    for arm, z in d.groupby("arm"):
        require(len(z) == 2 and set(z.portrait) == set(DEVELOPMENT), "Incomplete pair")
        nets = z[["net8", "net32", "net64"]]
        rows.append(
            dict(
                arm=arm,
                minimum=nets.min().min(),
                largest=nets.max().max(),
                interior=z.interior8.min(),
                seam=z[["block_err_p95", "half_err_p95"]].max().max(),
                eligible=bool(
                    arm[1:] in ELIGIBLE
                    and z.passed.eq(1).all()
                    and z[["net32", "net64"]].gt(1).all().all()
                    and nets.le(1.30).all().all()
                    and z.interior8.gt(1.02).all()
                ),
            )
        )
    out = pd.DataFrame(rows).set_index("arm")
    for m in ELIGIBLE:
        key = "r" + m[:4]
        if out.loc["r" + m, "minimum"] <= max(
            out.loc[key + tail, "minimum"] for tail in ("away", "neg")
        ):
            out.loc["r" + m, "eligible"] = False
    rank = sorted(
        out.index[out.eligible],
        key=lambda m: (-out.loc[m, "minimum"], out.loc[m, "seam"], SWAY[m[1:]].gain),
    )
    out["selected"] = out.index == (rank[0] if rank else "")
    return out.reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("job")
    a = p.parse_args()
    tables.save(a.out / "temporal_matches.csv", matches(a.root, a.job))
    contrast.gate(
        a.root,
        a.out,
        "temporal",
        "temporal",
        "rplain",
        "rhythmtemporal",
        tuple("r" + k for k in SWAY if k not in ELIGIBLE),
    )
    selection = rank(pd.read_csv(a.out / "temporal.csv"))
    tables.save(a.out / "temporal_rank.csv", selection)
    print(selection.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
