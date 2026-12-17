"""Compare the mixed package with individual solver, prompt and decoder changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import followup, intervals, report, tables
from .design import TRANSFER, DEVELOPMENT
from .tables import save

# Single ownership: the values in "method" are the actual inference switches.
FACTORIAL = {
    "full4": "mixwhole:whole",
    "split4": "mixsplit:fast",
    "adaptwhole": "mixteacher2:whole",
    "adaptsplit": "mixraw2:fast",
    "barewhole": "mixbase2:whole",
    "baresplit": "mixbare2:fast",
    "stylefour": "mixcal4:fast",
    "two": "mix2:plain",
}


def states(root, specs):
    reference = None
    keys = None
    for name, src in specs.items():
        job, m = src.split(":")
        folder = root / job
        cfg = json.loads((folder / "protocol.json").read_text())
        index = (
            cfg["pcm"],
            cfg["seed"],
            cfg["blocks"],
            cfg["mixed"],
            sorted(
                (r["portrait"], r["seed"])
                for r in tables.lines(folder / "guards.jsonl")
            ),
        )
        if keys is None:
            keys = index
        if index != keys or not cfg["mixed"] or cfg["blocks"] != 24:
            raise ValueError("Changed signal or seed")
        seq = [x for x in tables.lines(folder / "blocks.jsonl") if x["method"] == m]
        values = {(x["portrait"], x["i"]): x for x in seq}
        if len(seq) != len(values) or set(values) != {
            (p, k) for p, _ in keys[-1] for k in range(24)
        }:
            raise ValueError("Incomplete intervention")
        ref = values if reference is None else reference
        if reference is None:
            reference = values
        for k, r in values.items():
            # Equal media cursor, chunk counter, next random state and audio buffer.
            # The propagated latent and cue are experimental outcomes.
            if ref[k]["state"][:4] != r["state"][:4]:
                raise ValueError("Clock, audio or random state changed")

        def count(match):
            return sum(match(r, ref[k]) for k, r in values.items())

        times = np.array([r["ms"] for r in seq])
        yield dict(
            label=name,
            source=src,
            n=len(values),
            steps=cfg["steps"],
            rgb=count(lambda x, y: x["sha"] == y["sha"]),
            state=count(lambda x, y: x["state"] == y["state"]),
            cue=count(lambda x, y: x["state"][-1] == y["state"][-1]),
            profile=count(
                lambda x, y: x["state"][-1].split(",")[0]
                == y["state"][-1].split(",")[0]
            ),
            p50=np.median(times),
            p95=np.quantile(times, 0.95),
        )


def interaction(movement, controls, name):
    """Quantify the interaction on the matched log-displacement scale.

    A positive interaction indicates a smaller proportional movement cost of
    the split on the second sampler at this scale, not necessarily improvement.
    """
    a, b, c, d = controls
    for cadence in ("display", "raw"):
        t = movement[movement.clock == cadence]
        for metric in ("net8", "net32", "net64"):
            y = t.pivot(index="key", columns="arm", values=metric).loc[list(TRANSFER)]
            u = y[[a, b, c, d]].to_numpy()
            if not np.isfinite(u).all() or np.any(u <= 0):
                raise ValueError("Invalid displacement")
            x = np.log(u)
            delta = np.stack([x[:, 1] - x[:, 0], x[:, 3] - x[:, 2]], axis=1)
            matrix = np.column_stack((delta, delta[:, 1] - delta[:, 0]))
            m, lo, hi = map(np.exp, intervals.bootstrap(matrix))
            yield dict(
                clock=cadence,
                change=name,
                metric=metric,
                portraits=len(y),
                first=m[0],
                second=m[1],
                ratio=m[2],
                lower=lo[2],
                upper=hi[2],
                positive=int((matrix[:, -1] > 0).sum()),
            )


def matrix(root, out):
    save(out / "matrix_setup.csv", states(root, FACTORIAL))
    match = [
        followup.verify_states(root, FACTORIAL[a], FACTORIAL[b])
        for a, b in (("adaptsplit", "two"), ("split4", "stylefour"))
    ]
    if any(r["n"] != r["state"] for r in match):
        raise ValueError("Appearance function changed the generative trajectory")
    save(out / "matrix_decode.csv", match)
    groups = "mixed matrix mixed2"
    pairs = [
        ("step_whole", "full4", "barewhole"),
        ("step_split", "split4", "baresplit"),
        ("adapter_whole", "barewhole", "adaptwhole"),
        ("adapter_split", "baresplit", "adaptsplit"),
        ("display", "split4", "stylefour"),
        ("display", "adaptsplit", "two"),
        ("unadapted", "barewhole", "baresplit"),
        ("adapted", "adaptwhole", "adaptsplit"),
        ("raw", "full4", "split4"),
        ("overall", "full4", "two stylefour adaptsplit"),
        ("calibrated", "stylefour", "two"),
    ]
    specs = [(n, groups, a, b, TRANSFER) for n, a, b in pairs]
    save(out / "matrix.csv", report.effects(root, specs))
    t = pd.concat(
        [pd.read_csv(root / ("movement_" + g) / "movement.csv") for g in groups.split()]
    )
    a = ["full4", "split4"]
    b = ["barewhole", "baresplit"]
    c = ["adaptwhole", "adaptsplit"]
    rows = [
        r
        for label, arms in [("fewer", a + b), ("adapt", b + c), ("both", a + c)]
        for r in interaction(t, arms, label)
    ]
    save(out / "interactions.csv", rows)


def cue(root, out):
    labels = ["plain", "brief", "timed", "grouped", "oracle"]
    data = {
        "split4": FACTORIAL["split4"],
        **{"u" + x: "mixcue:" + x for x in labels},
        "full4": FACTORIAL["full4"],
    }
    index = list(states(root, data))
    if index[1]["state"] != 192 or index[1]["rgb"] != 192:
        raise ValueError("Control failed")
    save(out / "cue_setup.csv", index)
    ref = followup.verify_states(root, FACTORIAL["split4"], data["uplain"])
    if ref["state"] != ref["n"] or ref["rgb"] != ref["n"]:
        raise ValueError("Mismatched cue control")
    rows = [
        r
        for r in tables.lines(root / "mixcue" / "blocks.jsonl")
        if r["portrait"] == TRANSFER[0]
    ]
    whole = {
        r["i"]: r["state"][-1]
        for r in tables.lines(root / "mixwhole" / "blocks.jsonl")
        if r["portrait"] == TRANSFER[0] and r["method"] == "whole"
    }
    paired = []
    for r in rows:
        t = r["i"]
        one, two = r["reads"]
        common = whole[t]
        if r["method"] == "oracle" and (r["state"][-1] != common or one != two):
            raise ValueError("Cue-only oracle did not follow whole schedule")
        paired.append(
            dict(
                arm=r["method"],
                tick=t * 32,
                first=one["profile"],
                second=two["profile"],
                reference=common.split("'")[1],
            )
        )
    save(out / "cue_sequence.csv", sorted(paired, key=lambda r: (r["arm"], r["tick"])))
    specs = [
        ("clock", "cuemix", "uplain", "ubrief utimed ugrouped uoracle", TRANSFER),
        ("whole", "mixed cuemix", "full4", "utimed ugrouped uoracle", TRANSFER),
    ]
    save(out / "cue.csv", report.effects(root, specs))


def visible(root, out):
    y = pd.read_csv(root / "rhythmvis/rhythm.csv")
    b = pd.read_csv(root / "behavior_vprobe/behavior.csv")
    m = pd.read_csv(root / "movement_vprobe/movement.csv")
    z = (
        y[(y.view == "display") & (y.mirror == 0)]
        .set_index(["key", "arm"])
        .join(m[m.clock == "display"].set_index(["key", "arm"]), validate="1:1")
    )
    z = z.join(
        b[b.mirror == 0].set_index(["key", "arm"]), rsuffix="_face", validate="1:1"
    )
    ratio = ["interior8", "net8", "net32", "net64", "block_err_p95", "half_err_p95"]
    delta = ["sustained_ms", "half_lid", "speech_low_ms"]
    rows = []
    labels = sorted(set(z.index.get_level_values("arm")))
    for who in DEVELOPMENT:
        base = z.loc[(who, "vplain"), :]
        for arm in labels:
            r = z.loc[(who, arm), :]
            d = {k: r[k] / base[k] for k in ratio}
            d.update({k: r[k] - base[k] for k in delta})
            d["active_pp"] = 2.5 * (
                r["speech_low_ms"] / r["speech_n"]
                - base["speech_low_ms"] / base["speech_n"]
            )
            if not np.isfinite(list(d.values())).all():
                raise ValueError("Missing movement or speech diagnostic")
            ok = (
                d["interior8"] > 1
                and min(d["net32"], d["net64"]) >= 0.95
                and max(d["block_err_p95"], d["half_err_p95"]) <= 1.15
                and max(d["sustained_ms"], d["half_lid"]) <= 200
                and d["active_pp"] <= 3
            )
            rows.append(dict(portrait=who, arm=arm, passed=int(ok), **d))
    rank = pd.DataFrame(rows).groupby("arm")[["passed", "interior8"]].min()
    passed = rank.loc[rank.passed.eq(1) & ~rank.index.str.endswith("old")]
    print("eligible", passed.sort_values("interior8", ascending=False).to_dict())
    save(out / "visibility.csv", rows)
    save(
        out / "visibility_detail.csv",
        report.effects(
            root,
            [
                (
                    "support",
                    "vprobe",
                    "vplain",
                    " ".join(a for a in labels if a != "vplain"),
                    DEVELOPMENT,
                )
            ],
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("which", choices=["cue", "matrix", "visible"], nargs="+")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for label in args.which:
        {"cue": cue, "matrix": matrix, "visible": visible}[label](args.root, args.out)


if __name__ == "__main__":
    main()
