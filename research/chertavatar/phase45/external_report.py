"""Report matched diagnostics on the separate public-input roster."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .external import METHODS, SHIFTS
from .external_read import read
from .intervals import bootstrap, rnd


def table(root, job):
    src = root / job
    conf = json.loads((src / "protocol.json").read_text())
    method = conf["method"]
    split = METHODS[method][1] == "fast"
    allrows = list(map(json.loads, (src / "cases.jsonl").read_text().splitlines()))
    groups = list(read(src))
    if len(groups) != len(allrows):
        raise ValueError("Invalid renderer panel")
    traces = {}
    for report, (_, item, rows) in zip(allrows, groups, strict=True):
        key = item["key"]
        if report["method"] != method or any(
            item[k] != report[k] for k in ("pcm", "image", "frames", "key")
        ):
            raise ValueError("Unrelated run")
        wall = np.array([r["ms"] for r in rows])
        half = np.array([[r["front"], r["back"]] for r in rows])
        if not np.allclose(wall, half.sum(axis=1), atol=0.002) or not np.all(
            np.isfinite(half)
        ):
            raise ValueError("Invalid clock")
        if (
            sum(r["count"] for r in rows) != item["frames"]
            or sum(r["actions"] for r in rows) != report["actions"]
        ):
            raise ValueError("Lost observations")
        report["late"] = int((half > 640).sum()) if split else int((wall > 1280).sum())
        report["packets"] = len(rows) * (2 if split else 1)
        report["p95"] = np.quantile(wall, 0.95)
        report["first_p95"] = np.quantile(half[:, 0], 0.95)
        report["start_block"] = next(
            (i for i, r in enumerate(rows) if r["actions"]), len(rows)
        )
        if method in SHIFTS and any(r.get("shift") != SHIFTS[method] for r in rows):
            raise ValueError("Unverified conditioning offset")
        traces[key] = [(r["sha"], r["state"]) for r in rows]
    frame = pd.DataFrame(allrows).set_index("key")
    for code, kind in (("geom", "geometry"), ("iqa", "iqa")):
        folder = root / (code + job)
        meta = json.loads((folder / "complete.json").read_text())
        scores = pd.read_csv(folder / "cases.csv", dtype={"key": str}).set_index("key")
        if not scores.index.equals(frame.index) or meta != {
            "job": job,
            "cases": len(frame),
            "measure": kind,
        }:
            raise ValueError("Unmatched evaluation")
        if kind == "geometry":
            if not scores.frames.equals(frame.frames):
                raise ValueError("Wrong duration")
            scores = scores.drop(columns="frames")
        frame = frame.join(scores)
    return frame, traces


def paired(frames):
    for method, row in frames.items():
        if method == "whole":
            continue
        name = "split" if method in {"few", "guard"} else "whole"
        if name not in frames:
            continue
        ref = frames[name]
        for field in (
            "ms",
            "p95",
            "late",
            "first_p95",
            "musiq",
            "coverage",
            "correlation",
            "contrast",
            "lid",
            "dark_ticks",
            "jump_ticks",
            "frozen",
            "lag_ms",
        ):
            both = pd.concat([ref[field], row[field]], axis=1).dropna()
            if len(both) < 2:
                continue
            a, b = both.to_numpy().T
            estimate, lo, hi = bootstrap((b - a)[:, None])
            yield dict(
                control=name,
                trial=method,
                metric=field,
                cases=len(both),
                baseline=rnd(np.median(a)),
                candidate=rnd(np.median(b)),
                difference=rnd(estimate[0]),
                lower=rnd(lo[0]),
                upper=rnd(hi[0]),
            )


def audit(root, jobs, pilot=False):
    frames = {}
    views = {}
    for name in jobs:
        data, traces = table(root, name)
        method = data.method.iloc[0]
        if method in frames or len(data) != (1 if pilot else 20):
            raise ValueError("Missing or repeated scope")
        if frames:
            columns = [
                "image",
                "pcm",
                "frames",
                "seed",
                "blocks",
                "clips",
                "n",
                "ticks",
            ]
            if not data[columns].equals(next(iter(frames.values()))[columns]):
                raise ValueError("Non-identical inputs")
        frames[method] = data
        views[method] = traces
    if not pilot and "whole" not in frames:
        raise ValueError("No full-resolution temporal reference")
    if "split" in frames:
        for label in ("guard", "layout", "offset"):
            if label not in frames:
                continue
            for key, item in frames[label].iterrows():
                n = item["start_block"]
                if views[label][key][:n] != views["split"][key][:n]:
                    raise ValueError("Divergence before first action")
                if "guard" in frames and frames["guard"].loc[key, "start_block"] != n:
                    raise ValueError("Wrong initial trigger")
                if any(
                    a[1][:4] != b[1][:4]
                    for a, b in zip(views[label][key], views["split"][key], strict=True)
                ):
                    raise ValueError("Unmatched audio or RNG clock")
        for method in SHIFTS.keys() & frames.keys():
            for key, test in views[method].items():
                ref = views["split"][key]
                if not any(a != b for (a, _), (b, _) in zip(test, ref, strict=True)):
                    raise ValueError("No visible change")
                for (_, a), (_, b) in zip(test, ref, strict=True):
                    if len(a) != 9 or a[:6] != b[:6] or a[-1] != b[-1]:
                        raise ValueError("Shift affected audio, RNG, cue or reference")
    return {k: v.drop(columns=["image", "pcm"]) for k, v in frames.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--framing", action="store_true")
    parser.add_argument("--silent", action="store_true")
    a = parser.parse_args()
    frames = audit(a.root, a.jobs, a.pilot)
    d = pd.concat(frames.values())
    print(
        d.groupby("method")[["frames", "late", "dark_ticks", "clips", "seen", "clear"]]
        .sum()
        .to_string()
    )
    out = d.groupby("method")[
        ["ms", "musiq", "coverage", "contrast", "correlation", "lag_ms"]
    ]
    print(out.median().round(3).to_string())
    if not a.pilot:
        a.dest.mkdir(exist_ok=True, parents=True)
        if a.silent:
            from .quiet_control import audit as quiet

            detail, totals = quiet(a.root, dict(zip(frames, a.jobs, strict=True)))
            for part, result in [("speech_events", detail), ("silence", totals)]:
                result.to_csv(
                    a.dest / f"external_{part}.csv", index=False, lineterminator="\n"
                )
            print(totals.to_string(index=False))
        if a.framing:
            from .framing import framing

            shots = [
                framing(a.root, job, method, frames[method].index)
                for job, method in zip(a.jobs, frames, strict=True)
            ]
            pd.concat(shots).round(7).to_csv(
                a.dest / "external_framing.csv", index=False, lineterminator="\n"
            )
        d.round(7).to_csv(a.dest / "external_cases.csv", lineterminator="\n")
        pd.DataFrame(paired(frames)).to_csv(
            a.dest / "external_pairs.csv", index=False, lineterminator="\n"
        )


if __name__ == "__main__":
    main()
