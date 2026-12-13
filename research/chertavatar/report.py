"""Recompute the ChertAvatar tables with Python's standard library."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

EVIDENCE = Path(__file__).resolve().with_name("evidence")


def load(root, name):
    with (root / (name + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def paired(rows, key, n, methods):
    arms = defaultdict(dict)
    for row in rows:
        method = row["method"]
        idx = int(row[key])
        if idx in arms[method]:
            raise ValueError(f"Duplicate {method} {key} {idx}")
        arms[method][idx] = row
    if set(arms) != set(methods) or any(set(a) != set(range(n)) for a in arms.values()):
        raise ValueError(f"Incomplete paired sample for {key}")
    return arms


def latency(ms):
    return [
        round(median(ms), 2),
        round(quantiles(ms, n=100, method="inclusive")[94], 2),
    ]


def restarts(root, study):
    transfer = study == "transfer"
    methods = (
        ["joint", "prior", "restart", "both"]
        if transfer
        else ["joint", "strict", "temporary", "cue0", "cue7", "flip"]
    )
    arms = paired(load(root, study), "pair", 8, methods)
    if transfer:
        arms["volume"] = {
            i: arms[r["volume_choice"]][i] for i, r in arms["joint"].items()
        }
    result = {}
    for name, arm in arms.items():

        def values(k, arm=arm):
            return [float(r[k]) for r in arm.values()]

        shift = [abs(v) for v in values("shift_ms")]
        wins = sum(
            abs(int(arm[i]["shift_ms"])) < abs(int(ref["shift_ms"]))
            for i, ref in arms["joint"].items()
        )
        losses = sum(
            float(arm[i]["first_range"]) < 0.8 * float(ref["first_range"])
            for i, ref in arms["joint"].items()
        )
        result[name] = {
            "median_abs_ms": median(shift),
            "improved": wins,
            "range_losses": losses,
            "already_open": sum(map(int, values("at_edge"))),
            "jumps": sum(map(int, values("jumps"))),
            "pause_mae": round(median(values("quiet_mae")), 5),
            "body": round(median(values("body")), 5),
            "block_ms": latency(values("ms0") + values("ms1")),
        }
    return result


def pilot(root):
    rows = load(root, "pilot")
    methods = ["base", "oracle", "cue0", "cue7", "rms", "flip"]
    if any(r["method"] == "gate_rms" for r in rows):
        methods += [
            "fixed",
            "lora",
            "projection",
            "quiet_prompt",
            "gate_cue0",
            "gate_rms",
        ]
    arms = paired(rows, "clip", 13, methods)
    result = {}
    for name, arm in arms.items():

        def count(k, arm=arm):
            return sum(int(r[k]) for r in arm.values())

        if any(
            (r["quiet"], r["n"]) != (arms["base"][i]["quiet"], arms["base"][i]["n"])
            for i, r in arm.items()
        ):
            raise ValueError("Mismatched valid ticks")
        result[name] = {
            "mae": round(mean(float(r["mae"]) for r in arm.values()), 5),
            "false_open": count("false_open"),
            "eligible": count("quiet"),
            "missed": count("miss"),
        }
    return result


def drift(root):
    groups = defaultdict(list)
    for row in load(root, "drift"):
        groups[row["arm"]].append(row)
    result = {}
    for name, rows in groups.items():
        if [int(r["cycle"]) for r in rows] != list(range(96)):
            raise ValueError(f"Expected 96 ordered cycles for {name}")
        result[name] = {
            "worst_luma": round(max(abs(float(r["luma_shift"])) for r in rows), 2),
            "worst_rgb": round(max(float(r["rgb_shift"]) for r in rows), 2),
            "late_color": round(median(float(r["color_shift"]) for r in rows[-9:]), 2),
            "silent_open": sum(int(r["open_count"]) for r in rows[41:49]),
            "silent_valid": sum(int(r["valid"]) for r in rows[41:49]),
            "block_ms": latency([float(r[f"ms{i}"]) for r in rows for i in range(5)]),
        }
    return result


def results(root):
    tables = {}
    for name in ["transfer", "motion", "drift", "pilot", "activity"]:
        if not (root / (name + ".csv")).is_file():
            continue
        if name == "activity":
            tables[name] = {
                r["method"]: {
                    "balanced_accuracy": round(
                        (float(r["speech"]) + float(r["quiet"])) / 2, 5
                    )
                }
                for r in load(root, name)
            }
        elif name == "drift":
            tables[name] = drift(root)
        elif name == "pilot":
            tables[name] = pilot(root)
        else:
            tables[name] = restarts(root, name)
    if not tables:
        raise ValueError(f"No study tables in {root}")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    for title, rows in results(args.directory).items():
        print("\n##", title)
        keys = list(next(iter(rows.values())))
        print("| method |", " | ".join(keys), "|")
        print("| --- |" + " ---: |" * len(keys))
        for method, values in rows.items():
            print("|", method, "|", " | ".join(str(values[k]) for k in keys), "|")


if __name__ == "__main__":
    main()
