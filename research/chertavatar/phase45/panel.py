"""Evaluate every available paired exposure run. No raw samples leave the study."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import colors, longitudinal, report, tables, validation
from .outcomes import paired
from .selection import choose, rank


def color(root, names):
    found = {}
    for folder in sorted(root.glob("tonal*")):
        if not (folder / "complete.json").exists():
            continue
        src = json.loads((folder / "complete.json").read_text())["jobs"]
        for name in src:
            if name not in names:
                continue
            v = np.load(folder / f"{name}.npy", allow_pickle=False)
            if v.shape != (5628, 5) or not np.isfinite(v).all():
                raise ValueError("Missing color controls")
            result = colors.summarize(name, v)
            if name in found and result != found[name]:
                raise ValueError("Conflicting color summaries")
            found[name] = result
    if set(found) != set(names):
        raise ValueError(("Missing color inspection", set(names) - set(found)))
    return list(found.values())


def episodes(raw, labels):
    for name in labels:
        jobs = raw[raw.job == name]
        for _, s in jobs.groupby("base"):
            if len(s) != 1:
                raise ValueError("Unpaired episode")
            row = s.iloc[0]
            yield {
                "name": name,
                "pair": row.base,
                "key": row.key,
                "seed": row.seed,
                "group": row.group,
                "type": "treated" if name == row.guarded else "reference",
                "dark_s": row.dark_ticks / 25,
                "almost_black_s": row.black_ticks / 25,
                "longest_dark_s": row.dark_max_ticks / 25,
                "display_dark_s": row.display_dark_ticks / 25,
                "jump_ticks": row.jump_ticks,
                "frozen": row.frozen,
                "p50": row["median"],
                "p95": row.p95,
                "missed": row.packet_late if row.split else row.block_late,
            }


def assess(root, dest, pairs, moves, selected, *, extra=()):
    labels = [tag for pair in pairs for tag in pair]
    if len(labels) != len(set(labels)):
        raise ValueError("Use disjoint exposure pairs")
    all_runs = [*labels, *extra]
    full = pd.DataFrame(validation.matched(root, pairs))
    if not set(full.method) == {selected}:
        raise ValueError("Intervention does not match development screen")
    for base, arm in pairs:
        row = full.loc[full.job == base].iloc[0]
        match = json.loads((root / base / "protocol.json").read_text())
        if match.get("guard", "plain") != "plain":
            raise ValueError("Modified reference")
        if row.group == "discovery" and (row.key != "call07" or row.seed != 127135):
            raise ValueError("Unexpected validation pair")
    traces = longitudinal.arms(root, moves)
    if set(traces) != set(all_runs):
        raise ValueError(("Missing body tracks", set(all_runs) ^ set(traces)))
    contrast = list(pairs)
    if {"longwhole", "longraw4"}.issubset(labels):
        contrast.append(("longwhole", "longraw4"))
        contrast.extend(("longraw4", x) for x in extra)
    tables.save(dest / "guard.csv", full)
    tables.save(dest / "exposure.csv", episodes(full, labels))
    tables.save(dest / "long_motion.csv", longitudinal.pair_motion(traces, contrast))
    tables.save(
        dest / "lit_motion.csv", validation.clean_motion(traces, root, contrast)
    )
    tables.save(dest / "colour.csv", color(root, all_runs))
    report.long_runs(root, dest, [s[4:] for s in all_runs])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", nargs="+", default=[])
    p.add_argument("--moves", nargs="+", default=[])
    p.add_argument("--extra", nargs="+", default=[])
    p.add_argument("--more", nargs="+", default=[])
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    development = pd.DataFrame(paired(a.root, ["rescue01", "rescue02"]))
    z = rank(development)
    selected = choose(z)
    tables.save(a.output / "rank.csv", z)
    scores = list(paired(a.root, a.more))
    tables.save(
        a.output / "recover.csv",
        pd.concat([development, pd.DataFrame(scores)], ignore_index=True),
    )
    print("Development selection", selected)
    if a.pairs:
        if not selected:
            raise ValueError("No candidate qualified")
        assess(
            a.root,
            a.output,
            [tuple(x.split(":")) for x in a.pairs],
            a.moves,
            selected,
            extra=a.extra,
        )


if __name__ == "__main__":
    main()
