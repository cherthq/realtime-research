"""Reduce virtual-clock sweeps independently of private recordings and GPU runs."""

import argparse
from pathlib import Path

import pandas as pd

EXPECTED = {
    "grid": 3584,
    "stress": 3072,
    "inset": 1024,
    "standby": 1024,
    "prefetch": 1536,
    "commit": 4096,
    "guarded": 2048,
    "jitter": 1536,
    "combined": 1536,
    "headroom": 6144,
    "later": 2304,
}
POLICY = [
    "mode",
    "challenge",
    "active_reserve",
    "replace_reserve",
    "continuation_lead",
    "deadline_guard",
]
MATCH = ["phase", "packet_ms", "front", "suffix", "transport", "challenge"]


def reduce_scan(name, frame):
    keys = POLICY + ["packet_ms", "front", "suffix", "transport"]
    if (
        len(frame) != EXPECTED[name]
        or frame.isna().any().any()
        or set(frame.phase) != set(range(32))
        or frame.duplicated(keys + ["phase"]).any()
        or not frame.groupby(keys).size().eq(32).all()
        or (frame[["stalls_ms", "wait_ms", "late"]] < 0).any().any()
    ):
        raise ValueError(f"Incomplete or invalid scheduling sweep: {name}")
    groups = POLICY + (["front"] if name == "prefetch" else [])
    table = (
        frame.groupby(groups)
        .agg(
            n=("phase", "size"),
            p50=("wait_ms", "median"),
            p95=("wait_ms", lambda x: x.quantile(0.95)),
            average=("wait_ms", "mean"),
            late=("late", "sum"),
            underruns=("stalls_ms", lambda x: x.gt(0.05).sum()),
            max_gap_ms=("stalls_ms", "max"),
        )
        .reset_index()
    )
    table.insert(0, "experiment", name)
    if name in {"combined", "headroom", "later"}:
        if not frame.rollbacks.isin([0, 1]).all():
            raise ValueError("Expected at most one listening replacement")
        roll = frame.assign(
            gap_with_replacement=(frame.rollbacks == 1) & (frame.stalls_ms > 0.05)
        )
        policy = roll.groupby(groups)
        table["replacements"] = policy.rollbacks.sum().to_numpy()
        table["gaps_with_replacement"] = policy.gap_with_replacement.sum().to_numpy()
        if name in {"headroom", "later"}:
            if not frame.exposed_ms.between(0, 4 * 640).all():
                raise ValueError("Invalid duration with queued speech")
            table["exposed_ms"] = policy.exposed_ms.mean().to_numpy()
    return table


def schedules(folder):
    panels, starts = [], {}
    for name in EXPECTED:
        df = pd.read_csv(folder / (name + ".csv"))
        table = reduce_scan(name, df)
        if name in {"standby", "commit", "guarded"}:
            # Only continuations change. One missed or changed first packet
            # invalidates a comparison of reserves for subsequent packets.
            if not df.groupby(MATCH).wait_ms.nunique().eq(1).all():
                raise ValueError("Speech onset changed across continuation reserves")
            starts[name] = df.groupby(MATCH).wait_ms.first()
        if name == "prefetch":
            pairs = df.pivot(
                index=["phase", "packet_ms", "transport", "challenge"],
                columns="front",
                values="wait_ms",
            )
            if pairs.isna().any().any() or set(pairs) != {0.452, 0.545, 0.651}:
                raise ValueError("Unpaired history budgets")
            for index, row in table.iterrows():
                subset = pairs.xs(row.challenge, level="challenge")
                delta = subset[row.front] - subset[0.452]
                table.at[index, "earlier_with_prep"] = int((delta > 1).sum())
                table.at[index, "later_with_prep"] = int((delta < -1).sum())
                table.at[index, "paired_median_ms"] = delta.median()
        if name == "combined":
            # A delivery spike on packet two must leave first onset unchanged.
            by_start = df.pivot(
                index=["mode", "phase", "packet_ms", "front", "suffix", "transport"],
                columns="challenge",
                values="wait_ms",
            )
            if (
                set(by_start.columns) != {f"combined{n}" for n in (0, 40, 80, 120)}
                or set(df["mode"]) != {"two", "queue7", "stream7"}
                or by_start.isna().any().any()
                or (by_start.nunique(axis=1) != 1).any()
            ):
                raise ValueError("Unpaired combined stresses or changed first onset")
            starts[name] = df[df["mode"] == "stream7"].set_index(MATCH)
        if name in {"headroom", "later"}:
            paired = df.groupby([*MATCH[:-1], "replace_reserve"])
            leads = {4, 6} if name == "later" else {4, 5, 6, 7}
            challenges = (
                {"later3", "later4", "later5"}
                if name == "later"
                else {f"combined{n}" for n in (0, 40, 80, 120)}
            )
            if (
                set(df.continuation_lead) != leads
                or set(df.challenge) != challenges
                or set(df["mode"]) != {"stream7"}
                or set(df.replace_reserve.round(3)) != {0.14, 0.26, 0.38}
                or not paired.size().eq(len(leads) * len(challenges)).all()
                or not paired.wait_ms.nunique().eq(1).all()
            ):
                raise ValueError("Continuation lead changed first onset")
        if name == "headroom":
            reference = df[(df.continuation_lead == 4) & (df.replace_reserve == 0.14)]
            fields = ["wait_ms", "stalls_ms", "rollbacks"]
            if not reference.set_index(MATCH)[fields].equals(
                starts["combined"][fields]
            ):
                raise ValueError("Combined stress baseline changed")
        panels.append(table)
    for name in ("commit", "guarded"):
        if not starts[name].equals(starts["standby"]):
            raise ValueError(f"First onset mismatch for {name}")
    return pd.concat(panels, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Directory with all simulation CSVs")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = schedules(args.folder)
    if args.out:
        result.to_csv(args.out, index=False, lineterminator="\n", float_format="%.9g")
    print(result.to_string(index=False, na_rep="—"))
