"""Reduce private tracks to anonymous paired scores. No frames, audio, landmarks or paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def table(rows, dest):
    pd.DataFrame(rows).to_csv(
        dest, index=False, float_format="%.8g", lineterminator="\n"
    )


def drift(root, jobs, dest):
    rows = []
    for name in jobs:
        meta = json.loads((root / name / "protocol.json").read_text())
        chunks = read(root / name / "chunks.jsonl")
        samples = read(root / "score" / f"{name}.jsonl")
        assert len(chunks) == 480 and len(samples) == 3840
        assert all(v["i"] == j for j, v in enumerate(chunks))
        assert all((v["i"], v["j"]) == divmod(j, 8) for j, v in enumerate(samples))
        y = np.array([v["y"] for v in samples])
        shirt = np.array([v["shirt"] for v in samples])
        gap = np.array([v["gap"] for v in samples], float)
        color = shirt[:, [0, 2]] - shirt[:, [1]]

        def deviation(x, i):
            return np.linalg.norm(
                np.median(x[i * 40 : (i + 1) * 40], axis=0)
                - np.median(x[40:400], axis=0)
            )

        outside = np.r_[40:1600, 2000:3840]
        for i in range(96):
            seg = gap[i * 40 : (i + 1) * 40]
            row = {
                "arm": name,
                "cycle": i,
                "luma_shift": np.median(y[i * 40 : (i + 1) * 40])
                - np.median(y[40:400]),
                "rgb_shift": deviation(shirt, i),
                "color_shift": deviation(color, i),
                "open_count": int((seg > 0.08).sum()),
                "valid": int(np.isfinite(seg).sum()),
            }
            for j in range(5):
                row[f"ms{j}"] = chunks[i * 5 + j]["ms"]
            rows.append(row)
        # Movement summaries are computed on all eligible samples, before temporal pooling.
        print(
            name,
            meta["audio"],
            "gap p90",
            np.nanpercentile(gap[outside], 90),
            "torso median",
            np.nanmedian(np.array([s["torso"] for s in samples], float)[outside]),
        )
    table(rows, dest / "drift.csv")


def pilot(root, dest):
    def opening(x):
        return next(
            (i for i in range(1, len(x) - 1) if min(x[i], x[i + 1]) > 0.08), None
        )

    scores = read(root / "score/pilot.jsonl")
    inputs = read(root / "pilot/pilot.jsonl")
    assert len(scores) == len(inputs) == 13
    if (root / "score/parts.jsonl").is_file():
        extra = read(root / "score/parts.jsonl")
        for d, e, inp in zip(scores, extra, inputs, strict=True):
            assert d["i"] == e["i"] == inp["i"] and d["labels"] == e["labels"]
            assert d["curves"]["cue0"] == e["curves"]["cue0"]
            d["curves"].update(e["curves"])
            for source in ["cue0", "rms"]:
                method = "base" if any(inp["states"][source]) else "quiet_prompt"
                d["curves"]["gate_" + source] = d["curves"][method]
    rows = []
    for d in scores:
        curves = {k: np.array(v, dtype=float)[:25] for k, v in d["curves"].items()}
        labels = np.array(d["labels"], float)
        valid = np.isfinite(list(curves.values())).all(0) & np.isfinite(labels)
        valid[0] = False
        ref = curves.pop("reference")
        quiet = valid & (labels == 0) & (ref <= 0.08)
        for method, x in curves.items():
            rows.append(
                {
                    "clip": d["i"],
                    "kind": d["kind"],
                    "method": method,
                    "n": valid.sum(),
                    "mae": np.abs(x - ref)[valid].mean(),
                    "false_open": ((x > 0.08) & quiet).sum(),
                    "quiet": quiet.sum(),
                    "miss": int(opening(ref) is not None and opening(x) is None),
                }
            )
    table(rows, dest / "pilot.csv")


def track(r):
    records = []
    last = None
    for tick, face, motion in r["track"]:
        row = {
            "tick": tick,
            "scale": face[3] if face else np.nan,
            "gap": face[4] if face else np.nan,
        }
        if last is not None:
            l, rgt, h, bg = [
                np.asarray(v[:2]) / (tick - last) if v else np.full(2, np.nan)
                for v in motion
            ]
            row.update(
                head=np.linalg.norm(h - bg), body=np.linalg.norm((l + rgt) / 2 - bg)
            )
        records.append(row)
        last = tick
    return pd.DataFrame(records).set_index("tick")


def motion(root, name, dest):
    clips = read(root / name / "human.jsonl")
    tracks = {
        (r["key"], r["method"]): track(r)
        for r in read(root / "score" / f"{name}.jsonl")
    }
    assert len(clips) == 8 and len(tracks) == (40 if name == "transfer" else 56)
    rows = []
    for i, d in enumerate(clips):
        key = d["key"]
        k = d["cut"]
        a, b = np.rint(np.array(d["pause"]) * 25).astype(int)
        ref = tracks[key, "human"]
        joint = tracks[key, "joint"]

        def first(v, k=k, b=b):
            z = v.loc[k - 9 : b + 12].gap
            return z[z > 0.08].index[0] if (z > 0.08).any() else np.nan

        for method, result in d["results"].items():
            v = tracks[key, method]
            assert v.index.equals(ref.index)
            err = (v.gap - ref.gap).abs()
            post = v.loc[b : b + 9].gap
            z = v.loc[k : k + 31]
            jumps = 0
            for col in ["body", "head"]:
                for t in (k - 16, k, k + 16, k + 32):
                    if t in v.index:
                        nearby = v.loc[
                            (abs(v.index - t) <= 6) & (v.index != t), col
                        ].median()
                        jumps += int(
                            v.loc[t, col] > 2 * nearby
                            and v.loc[t, col] > joint.loc[t, col] + 1
                        )
            rows.append(
                {
                    "pair": i,
                    "method": method,
                    "unflagged": int(not d["warnings"]),
                    "volume_choice": d.get("rms_choice", ""),
                    "shift_ms": (first(v) - first(ref)) * 40,
                    "at_edge": int(v.loc[k - 9 : b + 12].gap.iloc[0] > 0.08),
                    "first_range": post.max() - post.min(),
                    "quiet_mae": err.loc[a + 3 : k - 1].mean(),
                    "first_mae": err.loc[b : b + 9].mean(),
                    "head": (z["head"] / z.scale).median() * 100,
                    "body": (z.body / z.scale).median() * 100,
                    "jumps": jumps,
                    "ms0": result["ms"][0],
                    "ms1": result["ms"][1],
                }
            )
    table(rows, dest / (name + ".csv"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    root = args.root
    dest = args.destination
    jobs = json.loads((root / "score/complete.json").read_text())
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("transfer", "motion"):
        if name in jobs:
            motion(root, name, dest)
    if "pilot" in jobs:
        pilot(root, dest)
        cues = json.loads((root / "cue/complete.json").read_text())
        table(
            [
                dict(
                    method=k,
                    **{
                        n: cues[k]["validation"][n]
                        for n in ["known", "speech", "quiet"]
                    },
                )
                for k in ("cue0", "cue7", "rms")
            ],
            dest / "activity.csv",
        )
    long = [name for name in ("mixed", "two", "four", "anchor") if name in jobs]
    if long:
        drift(root, long, dest)


if __name__ == "__main__":
    main()
