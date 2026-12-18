"""Audit all 1,648 paired blocks per method, with optional independent replays."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .external import panel
from .intervals import bootstrap, rnd
from .public_clock import MODES, ORDER


def load(file):
    return json.loads(file.read_text())


def identity(row):
    return row["sha"], row["saved"], tuple(row["state"])


def verify(row, key, i, method):
    if (
        (row["key"], row["i"], row["method"], row["seed"])
        != (key, i, method, 917228 + int(key))
        or not 0 < row["ms"] < 1e5
        or not 0 < row["front"] <= row["ms"]
        or not 0 <= row["back"] < row["ms"]
        or not abs(row["ms"] - row["front"] - row["back"]) < 0.002
        or len(row["state"]) != 9
        or row["state"][0] != (89 + 32 * (i + 1)) * 1920
    ):
        raise ValueError("Out of sequence or invalid measurement")
    for field in (row["sha"], row["saved"], *row["state"][2:8]):
        if len(field) != 64 or any(c not in "0123456789abcdef" for c in field):
            raise ValueError("Invalid renderer fingerprint")


def read(root, job, arm, matched, replay=None, pilot=False):
    src = root / job
    p, status = (load(src / f"{s}.json") for s in ("protocol", "complete"))
    items = panel(root / p["source"])
    if pilot:
        items = items[:1]
    n = sum((z["frames"] + 31) // 32 for z in items)
    if (
        p["order_seed"] != ORDER
        or p["arm"] != arm
        or p["pilot"] != pilot
        or p["roster"] != items
        or status["cases"] != len(items)
        or status["blocks"] != n
        or status["counters"] != {"SW": 0, "HW": 0}
        or status["exact"] != (None if arm == "cached" else n)
        or (arm != "cached" and (status["eager"] or status["replay"] < n * 4))
    ):
        raise ValueError(f"Failed public timing protocol in {job}")
    modes = MODES[arm]
    seq = list(map(json.loads, (src / "blocks.jsonl").read_text().splitlines()))
    if len(seq) != n * len(modes):
        raise ValueError("Incomplete arms")
    if replay:
        earlier = root / replay
        prior = load(earlier / "protocol.json")
        if prior["roster"] != items or prior["method"] != arm:
            raise ValueError("Different replay conditions")
        old = list(map(json.loads, (earlier / "blocks.jsonl").read_text().splitlines()))
        if len(old) != n:
            raise ValueError("Incomplete pre-recorded run")
    index = 0
    rng = random.Random(ORDER)
    rows = []
    for item in items:
        key = item["key"]
        for i in range((item["frames"] + 31) // 32):
            order = list(modes)
            rng.shuffle(order)
            record = dict(key=key, i=i, first=order[0])
            for j, m in enumerate(order):
                v = seq[index * len(modes) + j]
                verify(v, key, i, m)
                fingerprint = identity(v)
                group = (arm == "split", key, i)
                if matched.setdefault(group, fingerprint) != fingerprint:
                    raise ValueError(f"Media/state changed at {arm} {key} {i}")
                if replay and (
                    (old[index]["key"], old[index]["i"]) != (key, i)
                    or identity(old[index]) != fingerprint
                ):
                    raise ValueError(f"Public rerender changed at {arm} {key} {i}")
                for field in ("front", "back", "ms"):
                    record[f"{m}_{field}"] = v[field]
            rows.append(record)
            index += 1
    return pd.DataFrame(rows), status


def late(df, m):
    if m in {"split", "fast"}:
        return sum(int((df[m + "_" + k] > 640).sum()) for k in ("front", "back"))
    return int((df[m + "_ms"] > 1280).sum())


def summary(df, arm, a, b):
    per = []
    for key, part in df.groupby("key"):
        x, y = part[a + "_ms"], part[b + "_ms"]
        per.append(
            dict(
                comparison=arm,
                key=key,
                blocks=len(part),
                first_eager=(part["first"] == a).sum() if arm != "cached" else "",
                median_a=rnd(x.median()),
                median_b=rnd(y.median()),
                p95_a=rnd(x.quantile(0.95)),
                p95_b=rnd(y.quantile(0.95)),
                late_a=late(part, a),
                late_b=late(part, b),
                ratio=rnd(x.median() / y.median()),
            )
        )
    ratio = np.array([p["ratio"] for p in per])
    center = [np.median(ratio), None, None]
    if len(ratio) > 1:
        center = [v[0] for v in bootstrap(ratio[:, None])]
    result = dict(
        comparison=arm,
        cases=len(per),
        matched=len(df),
        packets=len(df) * (2 if arm == "split" else 1),
        method_a=a if arm != "cached" else "cached",
        method_b=b,
        a_p50=rnd(df[a + "_ms"].median()),
        b_p50=rnd(df[b + "_ms"].median()),
        a_p95=rnd(df[a + "_ms"].quantile(0.95)),
        b_p95=rnd(df[b + "_ms"].quantile(0.95)),
        b_front95=rnd(df[b + "_front"].quantile(0.95)),
        b_back95=rnd(df[b + "_back"].quantile(0.95)) if arm == "split" else "",
        late_a=late(df, a),
        late_b=late(df, b),
        ratio=rnd(center[0]),
        lo=rnd(center[1]),
        hi=rnd(center[2]),
        worst=rnd(ratio.min()),
    )
    return result, per


def spread(df, arm, a, b):
    # Cached and graph timings come from separate processes for this comparison.
    rows = []
    for method in (a, b):
        parts = ("ms", "front", "back") if arm == "split" else ("ms",)
        masks = [("all", np.ones(len(df), dtype=bool))]
        if arm != "cached":
            masks.extend(
                [("first", df["first"] == method), ("second", df["first"] != method)]
            )
        for side in parts:
            limit = 1280 if side == "ms" else 640
            for order, valid in masks:
                z = df.loc[valid, method + "_" + side]
                rows.append(
                    dict(
                        comparison=arm,
                        method=method if arm != "cached" or method == b else "cached",
                        side=side,
                        order=order,
                        samples=len(z),
                        late=(z > limit).sum(),
                        budget=limit,
                        fastest=rnd(z.min()),
                        median=rnd(z.median()),
                        p95=rnd(z.quantile(0.95)),
                        p99=rnd(z.quantile(0.99)),
                        slowest=rnd(z.max()),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--whole")
    p.add_argument("--split")
    p.add_argument("--cached")
    p.add_argument("--rerun", nargs=2)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    matched, rows, overall, whole = {}, [], [], None
    timing = []
    for j, arm in enumerate(MODES):
        job = getattr(a, arm)
        if job is None:
            continue
        prior = a.rerun[j] if a.rerun and j < 2 else None
        df, status = read(a.root, job, arm, matched, prior, a.pilot)
        if arm == "whole":
            whole = df
        if arm == "cached":
            if whole is None or not whole[["key", "i"]].equals(df[["key", "i"]]):
                raise ValueError("Stock cache requires the paired whole run")
            for k in ("ms", "front", "back"):
                df["whole_" + k] = whole["whole_" + k]
        item, part = summary(df, arm, *MODES["split" if arm == "split" else "whole"])
        if not a.pilot:
            timing.extend(
                spread(df, arm, *MODES["split" if arm == "split" else "whole"])
            )
        item["peak_gib"] = rnd(status["peak"] / 2**30)
        item["reserved_gib"] = rnd(status["reserved"] / 2**30)
        item["matches_prior"] = len(df) if prior else ""
        rows.extend(part)
        overall.append(item)
    if not overall:
        raise ValueError("Provide at least one matched trial")
    print(pd.DataFrame(overall).round(3).to_string(index=False))
    if not a.pilot:
        a.dest.mkdir(exist_ok=True, parents=True)
        for name, data in [("speed", overall), ("rates", rows), ("spread", timing)]:
            pd.DataFrame(data).to_csv(
                a.dest / f"external_{name}.csv", index=False, lineterminator="\n"
            )


if __name__ == "__main__":
    main()
