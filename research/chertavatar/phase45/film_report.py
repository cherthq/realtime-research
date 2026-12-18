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
from .continuous import movie_record, starts

TOTAL = 2001
BINS = list(range(0, TOTAL - 1, 250))


def metadata(root, name):
    path = root / name
    result = movie_record(path)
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
        if (
            i >= 3
            and split
            and (
                min(v["front"], v["back"]) <= 0
                or not math.isclose(v["front"] + v["back"], v["ms"], abs_tol=0.005)
            )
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
    if doc.get("realtime_slots", False):
        # Never present an intentionally paced run as a throughput result.
        row.pop("chert_rate")
        epoch = data[3]["slot"]
        begin = np.array([q["begin"] for q in data[3:]])
        done = np.array([q["until_pipe"] for q in data[3:]])
        slots = np.array([q["slot"] for q in data[3:]])
        if (
            not np.allclose(
                slots - epoch, 1.28 * np.arange(len(slots)), rtol=0, atol=1e-6
            )
            or not np.isfinite(begin).all()
            or not np.isfinite(done).all()
            or epoch < data[2]["until_pipe"]
            or (begin < slots - 1e-6).any()
            or (done - begin < block / 1000 - 1e-6).any()
            or (begin[1:] < done[:-1]).any()
        ):
            raise ValueError("Broken release clock")
        slack = 1000 * (1.28 - (done - slots))
        row.update(
            prefix_s=epoch,
            slot_late=int((slack < 0).sum()),
            min_slack_ms=float(slack.min()),
            p05_slack_ms=float(np.quantile(slack, 0.05)),
            slot_jitter_p95_ms=1000 * np.quantile(begin - slots, 0.95),
        )
    if split:
        for part in ["front", "back"]:
            x = np.asarray([d[part] for d in data[3:]])
            row[f"{part}_p95"] = np.quantile(x, 0.95)
            row[f"{part}_late"] = int((x > 640).sum())
    return row


def pacing(root, unpaced, paced):
    """Compare identical clocks and outputs across launch policies."""
    for first, second in zip(unpaced, paced, strict=True):
        a, b = metadata(root, first), metadata(root, second)
        if a.get("realtime_slots", False) or not b.get("realtime_slots", False):
            raise ValueError("Require unpaced and then paced")
        fields = (
            "image",
            "wave",
            "seed",
            "frames",
            "geometry",
            "method",
            "lowmem",
            "resident",
            "serial",
            "trim",
            "portrait",
        )
        if any(a.get(k) != b.get(k) for k in fields):
            raise ValueError("Changed configuration")
        left, right = (tables.lines(root / k / "stream.jsonl") for k in (first, second))
        service(a, left)
        service(b, right)

        def matched(*names):
            return sum(
                all(x[k] == y[k] for k in names)
                for x, y in zip(left, right, strict=True)
            )

        yield dict(
            control=first,
            test=second,
            blocks=len(left),
            clock=matched("start", "take"),
            rgb=matched("sha"),
            state=matched("state"),
        )


def movies(root, jobs):
    if len(jobs) != len(set(jobs)):
        raise ValueError("Repeated job")
    rows, docs, blocks = [], {}, {}
    media = set()
    paced = set()
    for name in jobs:
        doc = docs[name] = metadata(root, name)
        geometry = doc.get("geometry", "768x512")
        media.add((doc["image"], doc["wave"]))
        paced.add(doc.get("realtime_slots", False))
        if doc.get("alignment") is not None:
            raise ValueError("Exclude the clock intervention from all movie speeds")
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
        heat = doc.get("thermal", {"SW": 0, "HW": 0})
        if any(heat.values()):
            # Keep the image identity, never the speed or deadline measures.
            keep = {"path", "exact_n", "release", "fast", "cache"}
            row = {k: v for k, v in row.items() if k in keep}
        rows.append(
            {
                "job": name,
                "paced": doc.get("realtime_slots", False),
                "geometry": geometry,
                "frames": TOTAL,
                "clock_ok": not any(heat.values()),
                "sw_us": heat["SW"],
                "hw_us": heat["HW"],
                **row,
            }
        )
    if len(paced) != 1:
        raise ValueError("Keep fixed slots and unpaced timings separate")
    if len(media) != 1:
        raise ValueError("Input differs across clocks")
    for job, data in blocks.items():
        doc = docs[job]
        if doc["exact"] is None:
            continue
        control = doc["compare"]
        if control in blocks:
            control_doc, trace = docs[control], blocks[control]
        else:
            control_doc = metadata(root, control)
            trace = tables.lines(root / control / "stream.jsonl")
            service(control_doc, trace)
        if doc["geometry"] != control_doc["geometry"]:
            raise ValueError("Comparison changed resolution")
        if any(doc[k] != control_doc[k] for k in ("image", "wave", "seed")):
            raise ValueError("Different control input")
        for row, ref in zip(data, trace, strict=True):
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
    p.add_argument("--originals", nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.repeat:
        rows, _ = tables.paired(a.root, a.repeat)
        tables.save(a.out / "retest.csv", rows)
    if a.sizes:
        tables.save(a.out / "geometry.csv", tables.rates(a.root, a.sizes))
    if a.movies:
        h = movies(a.root, a.movies)
        target = "paced_movies.csv" if h[0]["paced"] else "movies.csv"
        tables.save(a.out / target, h)
    if a.originals:
        if not a.movies:
            p.error("Give paired paced movies")
        tables.save(a.out / "paced_matches.csv", pacing(a.root, a.originals, a.movies))
    if a.scores:
        if not a.movies:
            p.error("Give movie IDs to check scorer coverage")
        data = sections(a.root, a.scores, a.movies)
        for name, d in zip(["films", "film_images", "film_sync"], data, strict=True):
            tables.save(a.out / (name + ".csv"), d)


if __name__ == "__main__":
    main()
