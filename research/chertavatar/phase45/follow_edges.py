"""Where do large changes in mean brightness occur within a renderer block?"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .design import TRANSFER
from .follow_cheeks import ARMS, RANGES
from .follow_mouth import PEOPLE, SEEDS
from .follow_parts import manifest
from .follow_patches import read as probes
from .follow_tint import read as regions


def steps(t, y, clock="raw"):
    """Only consecutive observed changes, normalized by source time.

    For a two-tick displayed span, attribute half its change to each tick
    crossed. A missing observation on the input clock breaks the chain.
    """
    t = np.asarray(t, dtype=int)
    y = np.asarray(y, dtype=float)
    if len(t) != len(y) or np.any(np.diff(t) <= 0) or clock not in {"raw", "display"}:
        raise ValueError("Incorrect source clock")
    good = np.isfinite(y)
    gaps = np.cumsum(np.r_[1, np.diff(t) != 1] | (~good))
    use = good if clock == "raw" else good & ((t + 89) % 25 != 24)
    tt = t[use]
    intervals = np.diff(tt)
    change = np.abs(np.diff(y[use])) / intervals
    live = np.diff(gaps[use]) == 0
    if np.any(intervals[live] > 2):
        raise ValueError("Unmeasured gaps")
    half = live & (intervals == 2)
    ticks = np.r_[tt[1:][live], tt[1:][half] - 1]
    return ticks % 32, np.r_[change[live], change[half]]


def summary(tick, y, clock="raw"):
    phase, dist = steps(tick, y, clock)
    stats = []
    for group in (phase % 16 != 0, phase == 16, phase == 0):
        values = dist[group]
        if len(values) == 0:
            raise ValueError("Missing transition class")
        stats.extend([len(values), np.median(values), np.quantile(values, 0.95)])
    return dict(
        zip(
            (
                f"{prefix}_{metric}"
                for prefix in ("inside", "half", "block")
                for metric in ("n", "med", "p95")
            ),
            stats,
            strict=True,
        )
    )


def paired_jumps(ticks, trace):
    """Match each full-block edge to the midpoint immediately before it."""
    t = np.asarray(ticks, dtype=int)
    y = np.asarray(trace, dtype=float)
    if t.shape != y.shape or t.ndim != 1 or np.any(np.diff(t) <= 0):
        raise ValueError("Wrong luma timeline")
    windows = np.flatnonzero(t % 32 == 0)
    windows = windows[(windows >= 17) & (windows + 7 < len(t))]
    idx = windows[:, None] + np.arange(-17, 8)
    valid = np.isfinite(y[idx]).all(axis=1) & (np.diff(t[idx]) == 1).all(axis=1)
    if not valid.any():
        raise ValueError("No matched luma windows")
    for edge, offset in (("midpoint", 16), ("boundary", 0)):
        p = windows[valid] - offset
        base = y[p - 1]
        jump = y[p] - base
        size = np.abs(jump)
        use = size >= 0.25
        yield dict(
            event=edge,
            matched=len(p),
            signed=np.median(jump),
            absolute=np.median(size),
            positive=int((jump > 0).sum()),
            negative=int((jump < 0).sum()),
            eligible=int(use.sum()),
            **{
                f"back{k}": int((use & (np.abs(y[p + k] - base) <= size / 2)).sum())
                for k in (1, 3, 7)
            },
        )


def profile(ticks, trace):
    """Signed luma relative to the last frame before each complete block."""
    t = np.asarray(ticks, dtype=int)
    y = np.asarray(trace, dtype=float)
    if t.shape != y.shape or t.ndim != 1 or np.any(np.diff(t) <= 0):
        raise ValueError("Wrong profile clock")
    idx = np.flatnonzero(t % 32 == 0)
    idx = idx[(idx > 0) & (idx + 31 < len(t))]
    spans = idx[:, None] + np.arange(-1, 32)
    complete = np.isfinite(y[spans]).all(axis=1) & (np.diff(t[spans]) == 1).all(axis=1)
    if not complete.any():
        raise ValueError("Missing full blocks")
    data = y[spans[complete]]
    relative = data[:, 1:] - data[:, :1]
    delta = relative[:, :8].mean(axis=1) - relative[:, -8:].mean(axis=1)
    return {
        "blocks": len(delta),
        "early_minus_late": np.median(delta),
        "brighter": int((delta > 0).sum()),
        **{f"p{i}": v for i, v in enumerate(np.median(relative, axis=0))},
    }


def scene_traces(root):
    tables = pd.concat(
        (
            df
            for job in ["earlyregions", "regions04", "regions09", "regwhole"]
            for df in regions(root, job)
        ),
        ignore_index=True,
    )
    tables = tables[
        (tables.clock == "raw")
        & (tables.arm.isin(["plain", "trim"]) | tables.arm.str.startswith("whole-"))
    ]
    tables.loc[tables.arm.str.startswith("whole-"), "arm"] = "whole"
    face = dict(probes(root, "cheeks04"))
    for who, spans in RANGES.items():
        ticks = np.concatenate([np.arange(a * 32, b * 32) for a, b in spans])
        for probe in ["all", "wall", "cheek0", "cheek1"]:
            y = {}
            for arm in ARMS:
                if probe.startswith("cheek"):
                    g = face[who, arm, int(probe[-1])]
                    series = g.y.where(g.ok.eq(1))
                else:
                    g = tables[
                        (tables.key == who)
                        & (tables.area == probe)
                        & (tables.arm == arm)
                    ]
                    series = g.set_index("tick").sort_index().y
                if not np.array_equal(series.index, ticks):
                    raise ValueError("Unpaired brightness observations")
                y[arm] = series.to_numpy()
            common = np.isfinite(list(y.values())).all(axis=0)
            for arm, trace in y.items():
                key = {"portrait": who, "probe": probe, "arm": arm}
                yield key, ticks, np.where(common, trace, np.nan)


def read_rolls(root, screen):
    folder = root / ("lightquiet" if screen == "silent" else "lightmix")
    checks = json.loads((folder / "complete.json").read_text())
    series = pd.read_csv(folder / "series.csv")
    people = PEOPLE if screen == "silent" else TRANSFER
    arms = ("split", "whole") if screen == "silent" else ("short512",)
    full = {(p, arm, sd) for p in people for arm in arms for sd in SEEDS}
    groups = series.groupby(["portrait", "arm", "seed"])
    if len(checks) != len(full) or set(groups.groups) != full:
        raise ValueError("Incomplete brightness comparison")
    for q in checks:
        p, arm, sd = q["portrait"], q["arm"], q["seed"]
        full.remove((p, arm, sd))
        src = root / q["job"]
        if screen == "silent":
            (r,) = (
                r
                for r in manifest(src / "clips.jsonl")
                if r["portrait"] == p
                and r["seed"] == sd
                and r["arm"] == arm
                and not r["past"]
                and not r["future"]
            )
            proof = r["sha"]
            n = 96
        else:
            if json.loads((src / "protocol.json").read_text())["seed"] != sd:
                raise ValueError("Seed drift")
            recs = [r for r in manifest(src / "blocks.jsonl") if r["portrait"] == p]
            if [r["i"] for r in recs] != list(range(24)):
                raise ValueError("Missing blocks")
            proof = hashlib.sha256(
                b"".join(bytes.fromhex(r["sha"]) for r in recs)
            ).hexdigest()
            n = 768
        t = groups.get_group((p, arm, sd))
        if not (
            t.job.eq(q["job"]).all()
            and proof == q["sha"]
            and np.array_equal(t.tick, np.arange(n))
            and np.isfinite(t.y).all()
        ):
            raise ValueError("Wrong brightness source")
        yield p, arm, sd, t


def series(root, screen):
    for p, arm, sd, t in read_rolls(root, screen):
        for clock in ["raw"] if screen == "silent" else ["raw", "display"]:
            phase, y = steps(t.tick, t.y, clock)
            if set(phase) != set(range(32)):
                raise ValueError("Incomplete cycle")
            keys = {"portrait": p, "arm": arm, "seed": sd, "clock": clock}
            yield {
                **keys,
                **summary(t.tick, t.y, clock),
                **{f"p{i}": np.median(y[phase == i]) for i in range(32)},
            }


def ranks(rows):
    cols = [f"p{i}" for i in range(32)]
    if (
        rows.duplicated(["portrait", "arm", "clock", "seed"]).any()
        or rows[cols].isna().any().any()
    ):
        raise ValueError("Ambiguous source grid")
    for (who, arm, clock), a in rows.groupby(["portrait", "arm", "clock"]):
        if set(a.seed) != set(SEEDS):
            raise ValueError("Missing seed")
        v = a[cols].median(axis=0).to_numpy()
        yield {
            "portrait": who,
            "arm": arm,
            "clock": clock,
            "inside_med": a.inside_med.median(),
            "midpoint_med": v[16],
            "boundary_med": v[0],
            "strongest": int(v.argmax()),
            "boundary_rank": 1 + int((v > v[0]).sum()),
            "boundary_ties": int((v == v[0]).sum()) - 1,
            "seeds_above_inside": int((a.block_med > a.inside_med).sum()),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tables", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()

    def save(rows, file):
        rows.to_csv(args.tables / f"{file}.csv", index=False, float_format="%.10g")

    edges, timing, curves = [], [], []
    for key, ticks, y in scene_traces(args.root):
        edges.append(key | summary(ticks, y))
        timing.extend(key | {"seed": 0} | row for row in paired_jumps(ticks, y))
        if key["probe"] in ("all", "wall"):
            curves.append(key | {"seed": 0} | profile(ticks, y))
    save(pd.DataFrame(edges), "color_edges")
    if not args.partial:
        for who, arm, seed, trace in read_rolls(args.root, "mixed"):
            key = {"portrait": who, "probe": "all", "arm": arm, "seed": seed}
            timing.extend(key | row for row in paired_jumps(trace.tick, trace.y))
            curves.append(key | profile(trace.tick, trace.y))
    save(pd.DataFrame(timing), "light_returns")
    save(pd.DataFrame(curves), "light_profiles")
    sources = ["silent"] if args.partial else ["silent", "mixed"]
    a = pd.DataFrame(r for screen in sources for r in series(args.root, screen))
    save(a, "light_cycles")
    b = pd.DataFrame(ranks(a))
    save(b, "light_ranks")
    print(
        b.groupby(["clock", "arm"])[
            ["inside_med", "midpoint_med", "boundary_med", "boundary_rank"]
        ]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
