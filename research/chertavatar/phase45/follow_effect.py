"""Release a non-image table for full and partial history exchanges and raw onset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .follow_parts import manifest
from .follow_tint import duration, read, stats


def branch(t):
    raw = t.query("clock=='raw' and area in ['all','center']")
    a = raw.pivot(index="tick", columns="area", values="green")
    if len(a) != 384 or not np.all(np.diff(a.index) == 1) or a.isna().any().any():
        raise ValueError("Incomplete arm")
    effect = a.max(axis=1)
    hit = effect.to_numpy() > 0.005
    return dict(
        start=int(a.index.min()),
        blocks=int(hit.reshape(12, 32).any(axis=1).sum()),
        peak=effect.max(),
        **duration(hit),
    )


def check(archive, root, job, reader):
    trial = root / job
    q = json.loads((trial / "complete.json").read_text())
    x = json.loads((trial / "transfers.json").read_text())
    if q["arms"] != x["arms"] or x["checked"] != 9 or len(q["arms"]) != 18:
        raise ValueError("Missing mechanism checks")
    parts = manifest(trial / "decodes.jsonl")
    labels = json.loads((root / reader / "complete.json").read_text())
    if len(labels) != 20:
        raise ValueError("Missing dense coverage")
    for meta in labels:
        tag = meta["name"]
        if tag.endswith("-base"):
            rows = manifest(archive / ("longc" + tag[4:6]) / "blocks.jsonl")[
                : meta["frames"] // 32
            ]
            slots = [r for r in parts if r["arm"] == tag[:6] + "-missing"]
            if len(slots) != (206 if tag[:6] == "call04" else 143) or any(
                rows[t["i"]]["sha"] != t["sha"] for t in slots
            ):
                raise ValueError("Filled blocks differ")
        else:
            rows = [r for r in parts if r["arm"] == tag]
            if len(rows) != 12 or any(
                (r["source"] - r["recipient"]) % 25
                or r["step"] != i
                or r["i"] != r["recipient"] + i
                for i, r in enumerate(rows)
            ):
                raise ValueError("Wrong audio phase")
        if (
            hashlib.sha256(b"".join(bytes.fromhex(t["sha"]) for t in rows)).hexdigest()
            != meta["proof"]
        ):
            raise ValueError("Mismatched roll")
    return q["arms"]


def cuts(root):
    base = pd.read_csv(root / "seambase" / "transitions.csv")
    ext = pd.read_csv(root / "seamplus" / "transitions.csv")
    key = ["portrait", "boundary", "arm", "component", "mirror", "ticks"]
    if len(base) != 120 or len(ext) != 264 or ext.duplicated(key).any():
        raise ValueError("Incomplete cut assessment")
    pd.testing.assert_frame_equal(
        base.sort_values(key).reset_index(drop=True),
        ext.query("component=='full'").sort_values(key).reset_index(drop=True),
        atol=1e-6,
        rtol=1e-6,
    )
    if not ext.valid.eq(1).all():
        raise ValueError("Inspect missing face tracks before reporting cuts")
    return ext


def main():
    p = argparse.ArgumentParser()
    for key in ["archive", "root", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--job", default="parts01")
    p.add_argument("--reader", default="scope01")
    a = p.parse_args()
    proof = check(a.archive, a.root, a.job, a.reader)
    t = pd.concat(read(a.root, a.reader), ignore_index=True)
    p = t[t.arm.str.endswith("-base")].copy()
    p["arm"] = "plain"
    for key, n in [("call04", 318), ("call09", 235)]:
        z = p[(p.key == key) & (p.area == "all")]
        if not np.array_equal(z.tick, np.arange(n * 32)):
            raise ValueError("Missing early history")
    report = pd.DataFrame(stats(p))
    entries = []
    for who, num, src in [
        ("call04", 290, "earlyregions"),
        ("call04", 304, "earlyregions"),
        ("call09", 216, "regions09"),
        ("call04", 290, "regions04"),
        ("call04", 304, "regions04"),
    ]:
        frame = pd.concat(read(a.root, src), ignore_index=True)
        for arm in ("restart", "control", "healthy", "reverse", "sham"):
            code = f"{arm}-{num}"
            rec = branch(frame[frame.arm == code])
            entries.append(
                {
                    "key": who,
                    "boundary": num,
                    "series": src,
                    "arm": arm,
                    "component": "full",
                    **rec,
                }
            )
            if src == "regions04" or arm in ("restart", "control"):
                continue
            for comp in ("mean", "spatial"):
                label = f"{who}-{comp}-{code}"
                item = branch(t[t.arm == label])
                if rec["start"] != item["start"] or proof[label] != item["blocks"]:
                    raise ValueError("Partial control mismatch")
                entries.append(
                    {
                        "key": who,
                        "boundary": num,
                        "series": src,
                        "arm": arm,
                        "component": comp,
                        **item,
                    }
                )
    checks = pd.DataFrame(entries)
    cuts(a.root).to_csv(a.out / "transitions.csv", index=False, float_format="%.9g")
    report.to_csv(a.out / "color_onset.csv", index=False, float_format="%.8g")
    checks.to_csv(a.out / "color_transfer.csv", index=False, float_format="%.8g")
    print(
        checks.pivot(
            index=["series", "boundary", "arm"], columns="component", values="blocks"
        ).to_string()
    )
    print(
        report[["key", "area", "first", "ticks", "events", "peak"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
