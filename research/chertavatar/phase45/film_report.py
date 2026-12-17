"""Release aggregate diagnostics for continuous video and independent repetitions.

No user audio, transcripts, video, or file checksums in these tables. The clock
used for upstream is the interval printed by that CLI. Chert also counts the
opening RGB, sending the RGB pipe, hashing per-block results and x264 drain.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import tables
from .continuous import starts

TOTAL = 2001
BINS = list(range(0, TOTAL - 1, 250))


def metadata(root, name):
    path = root / name
    result = json.loads((path / "complete.json").read_text())
    protocol = json.loads((path / "protocol.json").read_text())
    if any(result[k] != v for k, v in protocol.items()):
        raise ValueError(f"Changed protocol {name}")
    if result["frames"] != TOTAL or result["seed"] != 42:
        raise ValueError("Expected full continuous movie")
    return result


def service(doc, data):
    n = doc["frames"]
    split = doc["method"] == "fast"
    seq = starts(n)
    if len(data) != len(seq) or len(seq) != doc["blocks"]:
        raise ValueError("Length mismatch")
    for i, (t, v) in enumerate(zip(seq, data, strict=True)):
        if v["start"] != t or v["take"] != min(n - t, 25 if t == 0 else 32):
            raise ValueError("Overlapping or skipped media")
        if not (0 < v["ms"] < 1e6 and 0 <= v["until_pipe"] <= doc["clock"]):
            raise ValueError("Invalid clock")
        if i > 0 and v["until_pipe"] < data[i - 1]["until_pipe"]:
            raise ValueError("Clock goes backwards")
        if i >= 3 and split:
            if min(v["front"], v["back"]) <= 0 or not math.isclose(
                v["front"] + v["back"], v["ms"], abs_tol=0.005
            ):
                raise ValueError("Inconsistent service interval")
    cost = np.asarray([d["ms"] for d in data])
    block = cost[3:]
    wanted = {
        "active": cost.sum() / 1000,
        "p50": np.median(block),
        "p95": np.quantile(block, 0.95),
        "first_rgb": data[0]["until_pipe"],
        "fps": n / doc["clock"],
    }
    if any(not math.isclose(doc[k], v) for k, v in wanted.items()):
        raise ValueError("Clock field mismatch")
    if doc["active"] > doc["clock"] + 0.001 or doc["exact"] not in (None, len(seq)):
        raise ValueError("Invalid run status")
    sha = hashlib.sha256("".join(d["sha"] for d in data).encode()).hexdigest()
    if doc["sha"] != sha:
        raise ValueError("Media hash mismatch")
    row = {
        "path": doc["method"],
        "opening_s": doc["first_rgb"],
        "open_session_s": doc["load"],
        "chert_s": doc["clock"],
        "chert_rate": doc["fps"],
        "active_s": doc["active"],
        "peak_gib": doc["peak"] / 2**30,
        "steady": len(block),
        "p50": wanted["p50"],
        "p95": wanted["p95"],
        "max_ms": block.max(),
        "block_late": int((block > 1280).sum()),
        "exact_n": doc["exact"],
    }
    if split:
        for part in ["front", "back"]:
            x = np.asarray([d[part] for d in data[3:]])
            row[f"{part}_p95"] = np.quantile(x, 0.95)
            row[f"{part}_late"] = int((x > 640).sum())
    return row


def movies(root, jobs):
    if len(jobs) != len(set(jobs)):
        raise ValueError("Repeated job")
    rows, docs, blocks = [], {}, {}
    media = set()
    for name in jobs:
        doc = docs[name] = metadata(root, name)
        geometry = doc.get("geometry", "768x512")
        media.add((doc["image"], doc["wave"]))
        if "release" in doc:
            if not (0 < doc["generation_seconds"] <= doc["script_seconds"] + 0.01):
                raise ValueError("Unexpected vendor clocks")
            row = {
                "path": "upstream",
                "release": doc["release"][:10],
                "fast": doc["fast"],
                "cache": doc["cache"],
                "vendor_script_s": doc["script_seconds"],
                "vendor_gen_s": doc["generation_seconds"],
                "vendor_gen_rate": TOTAL / doc["generation_seconds"],
            }
        else:
            data = blocks[name] = [
                json.loads(line)
                for line in (root / name / "stream.jsonl").read_text().splitlines()
            ]
            row = service(doc, data)
        rows.append({"job": name, "geometry": geometry, "frames": TOTAL, **row})
    if len(media) != 1:
        raise ValueError("Input differs across clocks")
    for job, data in blocks.items():
        doc = docs[job]
        if doc["exact"] is None:
            continue
        control = doc["compare"]
        if doc["geometry"] != docs[control]["geometry"]:
            raise ValueError("Comparison changed resolution")
        for row, ref in zip(data, blocks[control], strict=True):
            if any(row[k] != ref[k] for k in ["start", "take", "sha", "state"]):
                raise ValueError("Failed continuous exact check")
    return rows


def sections(root, sets, jobs):
    frames, aligns = [], []
    for key in sets:
        doc = json.loads((root / key / "complete.json").read_text())
        d = pd.read_csv(root / key / "sections.csv")
        if len(d) != doc["rows"] or sorted(d.job.unique()) != sorted(doc["jobs"]):
            raise ValueError("Inconsistent film manifest")
        (frames if doc["metric"] == "visuals" else aligns).append(d)
    v, s = pd.concat(frames), pd.concat(aligns)
    target = {(name, t) for name in jobs for t in BINS}
    expected = {(name, t, j) for name, t in target for j in [-120, 0, 120]}
    if len(v) != len(target) or set(zip(v.job, v["at"])) != target:
        raise ValueError("Missing or duplicated images")
    if len(s) != len(expected) or set(zip(s.job, s["at"], s.injected)) != expected:
        raise ValueError("Missing or duplicated sync scores")
    if (
        not (v["size"] == 250).all()
        or not (v.groupby("job").samples.sum() == 125).all()
    ):
        raise ValueError("Incorrect image schedule")
    if not np.isfinite(v.musiq).all() or not np.isfinite(s["corr"]).all():
        raise ValueError("Invalid image or audio")
    rows = []
    for job in jobs:
        g = s[s.job == job]
        raw = g[g.injected == 0]
        q = v[v.job == job]
        if any(g[k].nunique() != 1 for k in ("container_ms", "delay_ms", "corr")):
            raise ValueError("Waveform alignment changed")
        valid = raw.lag_ms.dropna()
        pivot = g.pivot(index="at", columns="injected", values="lag_ms").dropna()
        control = pivot[120] - pivot[-120]
        rows.append(
            {
                "job": job,
                "frames_checked": int(q["size"].sum()),
                "pictures": int(q.samples.sum()),
                "musiq": np.average(q.musiq, weights=q.samples),
                "dark": q.dark.sum(),
                "black": q.black.sum(),
                "repeats": q.still.sum(),
                "corr": raw["corr"].iloc[0],
                "container_ms": raw.container_ms.iloc[0],
                "delay_ms": raw.delay_ms.iloc[0],
                "total_sections": len(raw),
                "visible": raw.visible.sum(),
                "scored": len(valid),
                "median_lag": valid.median(),
                "mean_abs": valid.abs().mean(),
                "offset_controls": len(control),
                "span_ms": control.median(),
            }
        )
    return rows, v.sort_values(["job", "at"]), s.sort_values(["job", "at", "injected"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repeat", nargs="+")
    p.add_argument("--sizes", nargs="+")
    p.add_argument("--movies", nargs="+")
    p.add_argument("--scores", nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.repeat:
        rows, _ = tables.paired(a.root, a.repeat)
        tables.save(a.out / "retest.csv", rows)
    if a.sizes:
        tables.save(a.out / "geometry.csv", tables.rates(a.root, a.sizes))
    if a.movies:
        tables.save(a.out / "movies.csv", movies(a.root, a.movies))
    if a.scores:
        if not a.movies:
            p.error("Give movie IDs to check scorer coverage")
        data = sections(a.root, a.scores, a.movies)
        for name, d in zip(["films", "film_images", "film_sync"], data, strict=True):
            tables.save(a.out / (name + ".csv"), d)


if __name__ == "__main__":
    main()
