"""Require matched trajectories before comparing two native 4:3 outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervals, shared, tables
from .checks import require
from .detail import ITEMS, NORM, TRANSFER, ticks


def proof(root):
    def load(job, width, trim, digest):
        d = root / job
        cfg = json.loads((d / "protocol.json").read_text())
        require(
            cfg["width"] == width
            and cfg["height"] == width * 3 // 4
            and cfg["trim"] == trim
            and not cfg["calibrated"]
            and cfg["look"] == 7
            and cfg["save"] == (job in ITEMS.values()),
            "Mismatched trajectory settings",
        )
        require(
            [(g["portrait"], g["seed"]) for g in tables.lines(d / "guards.jsonl")]
            == [(p, shared.SEED + int(p[-2:]) - 1) for p in TRANSFER],
            "Unmatched starting seeds",
        )
        # shared.reference checks all control settings at its original raster.
        if width == 512:
            return shared.reference(d, "mixed", 24, digest, "fast")
        require(
            cfg["pcm"] == digest
            and cfg["blocks"] == 24
            and cfg["mixed"]
            and cfg["steps"] == 4
            and cfg["modes"] == "fast"
            and cfg["seed"] == shared.SEED
            and (d / "complete.json").is_file(),
            "Unverified large arm",
        )
        initial = {
            r["portrait"]: r["initial"] for r in tables.lines(d / "guards.jsonl")
        }
        records = tables.lines(d / "blocks.jsonl")
        data = {
            (r["portrait"], r["i"]): (r["sha"], r["state"])
            for r in records
            if r["method"] == "fast"
        }
        require(len(data) == len(records) == 192, "Missing large blocks")
        return initial, data

    digest = json.loads((root / "pace512" / "protocol.json").read_text())["pcm"]
    control = {
        k: load(j, k, k == 640, digest)
        for k, j in [(512, "pace512"), (640, "pacebank")]
    }
    derived = tables.lines(root / "detaildown" / "blocks.jsonl")
    require(
        len(derived) == 192
        and {(r["portrait"], r["i"]): r["from_rgb"] for r in derived}
        == {k: v[0] for k, v in control[640][1].items()},
        "Wrong resized input",
    )
    for name, job in ITEMS.items():
        width = 640 if name == "large" else 512
        init, data = load(job, width, name != "small", digest)
        thumb, raw = control[width]
        same = sum(data[k][0] == v[0] for k, v in raw.items())
        states = sum(data[k][1] == v[1] for k, v in raw.items())
        require(
            thumb == init
            and raw.keys() == data.keys()
            and states == 192
            and (name == "trim" or same == 192),
            "Unmatched execution",
        )
        yield dict(
            arm=name,
            width=width,
            openings=len(init),
            blocks=len(data),
            rgb=same,
            state=states,
        )


def assemble(iqa, dino, motion, facial, speech):
    keys = ["key", "arm"]
    cases = {(k, c) for k in TRANSFER for c in ITEMS}
    for sample in (iqa, dino, motion, facial, speech):
        require(set(map(tuple, sample[keys].values)) == cases, "Missing matched case")
    for source, dense, grids in [(iqa, False, {512, 640}), (dino, True, {512})]:
        by = source.groupby([*keys, "grid"])
        want = {(i, int(t)) for i in range(24) for t in ticks(i, dense)}
        require(
            set(source.grid) == grids
            and len(by) == len(cases) * len(grids)
            and all(
                len(g) == len(want) and set(zip(g.block, g.tick, strict=True)) == want
                for _, g in by
            ),
            "Inconsistent sampling",
        )
    r = (
        iqa.groupby([*keys, "grid"])
        .musiq.mean()
        .unstack()
        .rename(columns={512: "image512", 640: "image640"})
    )
    r["similarity"] = dino.groupby(keys).score.mean()
    m = motion[motion.clock.eq("display")].set_index(keys)
    require(m.index.is_unique and len(m) == len(cases), "Missing display path")
    for lag in (8, 32, 64):
        r[f"net{lag}"] = m[f"net{lag}"]
    for v in (0, 1):
        f = facial[facial.mirror.eq(v)].set_index(keys)
        require(
            f.index.is_unique and len(f) == len(cases) and f.ticks.eq(768).all(),
            "Missing orientation",
        )
        for c in (
            "coverage",
            "below70_400",
            "idle_open_ms",
            "eye10",
            "mouth_jerk95",
            "lip_detail",
            "blink_like",
        ):
            r[c + ("_normal" if v == 0 else "_mirror")] = f[c]
    cols = keys + ["section", "injected"]
    require(
        not speech.duplicated(cols).any()
        and len(speech) == len(cases) * 5 * 4
        and set(speech.section) == {"all", "voice1", "voice2", "voice3", "voice4"}
        and set(speech.injected) == {-120, 0, 120, 2920},
        "Missing utterances or displaced controls",
    )
    s = speech.set_index(cols)
    for part, data in (
        ("all", s.loc[s.index.get_level_values("section") == "all"]),
        ("segments", s.loc[s.index.get_level_values("section") != "all"]),
    ):
        for measure, val in [("distance", "distance"), ("abs", "lag_ms")]:
            vals = data.xs(0, level="injected")[val]
            r[f"{part}_{measure}"] = vals.abs().groupby(level=keys).mean()
        delta = (
            data.xs(120, level="injected").lag_ms
            - data.xs(-120, level="injected").lag_ms
        )
        r[f"{part}_span"] = delta.groupby(level=keys).median()
    require(
        np.isfinite(r.to_numpy()).all(), "Missing paired face or speech observations"
    )
    return r.reset_index()


def summarize(d):
    require(
        not d[["key", "arm"]].duplicated().any()
        and set(d.arm) == set(ITEMS)
        and len(d) == 24
        and set(d.key) == set(TRANSFER)
        and np.isfinite(d.drop(columns=["key", "arm"])).all().all(),
        "Incomplete paired film",
    )
    for ref, target in (("small", "trim"), ("small", "large"), ("trim", "large")):
        a, b = (
            d[d.arm.eq(label)].set_index("key").drop(columns="arm").loc[list(TRANSFER)]
            for label in (ref, target)
        )
        x = b - a
        movement = [k for k in a if k.startswith("net")]
        require((a[movement] > 0).all().all(), "Undefined movement ratio")
        x[movement] = b[movement] / a[movement]
        mid, lo, hi = intervals.bootstrap(x.values)
        for j, c in enumerate(x):
            yield dict(
                control=ref,
                test=target,
                metric=c,
                mode="ratio" if c in movement else "change",
                a=a[c].median(),
                b=b[c].median(),
                estimate=mid[j],
                low=lo[j],
                high=hi[j],
                count=len(x),
                up=int(x[c].gt(int(c in movement)).sum()),
            )


def decide(d, t):
    for ref in ("small", "trim"):
        x = t[t.control.eq(ref) & t.test.eq("large")].set_index("metric")
        effect = x.estimate
        sides = d[d.arm.isin([ref, "large"])]
        image = x.loc[["image512", "image640"]]
        metrics = {
            "appearance": image.estimate.gt(1).all() and image.low.gt(0).all(),
            "similarity": effect["similarity"] >= 0,
            "movement": effect[["net8", "net32", "net64"]].between(0.95, 1.15).all(),
            "coverage": sides[["coverage_normal", "coverage_mirror"]]
            .ge(0.95)
            .all()
            .all(),
            "face": effect[
                [
                    "below70_400_normal",
                    "below70_400_mirror",
                    "idle_open_ms_normal",
                    "idle_open_ms_mirror",
                ]
            ]
            .le(0)
            .all(),
            "sound": effect[
                [a + "_" + k for a in ("all", "segments") for k in ("abs", "distance")]
            ]
            .le(0)
            .all(),
            "injected": sides[["all_span", "segments_span"]]
            .median()
            .between(200, 280)
            .all(),
        }
        yield dict(control=ref, **metrics, eligible=all(metrics.values()))


def read(root):
    def df(job, file):
        return pd.read_csv(root / job / (file + ".csv"))

    def lookup(q):
        q["arm"] = q.arm.map({v + ":fast": k for k, v in NORM.items()})
        return q

    iqa = df("detailiqa", "each")
    dino = lookup(df("detailphoto", "quality")).assign(grid=512)
    move = df("detailmove", "movement")
    face = df("detailface", "faces")
    voice = lookup(df("detailclock", "alignment"))
    return assemble(iqa, dino, move, face, voice)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    matches = list(proof(args.root))
    d = read(args.root)
    t = pd.DataFrame(summarize(d))
    gate = pd.DataFrame(decide(d, t))
    for name, df in [
        ("exact", matches),
        ("cases", d),
        ("metrics", t),
        ("decision", gate),
    ]:
        tables.save(args.out / f"detail_{name}.csv", df)
    print(pd.DataFrame(matches).to_string(index=False))
    print(gate.to_string(index=False))
    print(t[t.test.eq("large") & t.control.eq("trim")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
