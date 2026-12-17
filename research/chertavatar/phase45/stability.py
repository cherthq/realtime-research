"""Long-run trace. Pair the same four samples per block in every 32 s cycle.

In addition to the predefined 5 s excerpts, use all *complete* cycles at the
uniform measurement rate. Do not give the dense excerpts more weight. Within
a cycle, 100 frames share one trajectory. Never treat them as 100 people.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .horizon import CYCLE, TICKS, count
from .intervals import read, rnd


def series(job, rows):
    cycles = defaultdict(dict)
    n = count(1800)
    keys = set()
    for row in rows:
        i, j = int(row["i"]), int(row["j"])
        keys.add(row["key"])
        if (
            row["job"] != job
            or not (0 <= i < n and 0 <= j < TICKS)
            or abs(float(row["t"]) - (i * TICKS + j + 1) / 25) > 1e-5
        ):
            raise ValueError("Invalid source")
        if j % 8 != 2:
            continue
        p = (i % CYCLE, j)
        owner = cycles[i // CYCLE]
        if p in owner:
            raise ValueError("Duplicate phase")
        owner[p] = row
    if len(keys) != 1 or sum(map(len, cycles.values())) != 4 * n:
        raise ValueError("Missing time or session mixed")
    origin = cycles[0]
    labels = sorted(origin)
    for k in range(n // CYCLE):
        zone = cycles[k]
        if labels != sorted(zone) or len(labels) != 4 * CYCLE:
            raise ValueError("Time mismatch")
        rec = {
            "job": job,
            "key": next(iter(keys)),
            "cycle": k,
            "end": 32 * (k + 1),
            "frames": len(labels),
            "face": sum(int(zone[j]["ok"]) for j in labels),
        }
        for dim in (
            "luma",
            "detail",
            "photo",
            "warm",
            "cx",
            "cy",
            "size",
            "gape",
            "left",
            "right",
            "iris",
            "yaw",
        ):
            x = np.asarray(
                [[float(d[j][dim] or "nan") for j in labels] for d in [origin, zone]]
            )
            ok = np.isfinite(x).all(axis=0)
            if dim in ("luma", "detail", "photo", "warm") and not ok.all():
                raise ValueError("Missing nonface data")
            if not ok.any():
                rec[dim] = rec["d_" + dim] = ""
                continue
            a, b = x[:, ok]
            rec[dim] = rnd(np.median(b))
            rec["d_" + dim] = rnd(np.median(b - a))
        yield rec


def excursions(values):
    x = np.asarray(values, float).reshape(-1)
    if len(x) < 800 or not np.isfinite(x).all() or np.min(x) < 0 or np.max(x) > 255:
        raise ValueError("Expected a complete first 32 seconds")
    return deviations(x, np.median(x[:800]))


def deviations(values, anchor):
    """Use the source's original calibration in short, paired replays."""
    from .face_report import spans

    x = np.asarray(values, float).reshape(-1)
    if not len(x) or not np.isfinite(x).all() or np.min(x) < 0 or np.max(x) > 255:
        raise ValueError("Unusable luminance")
    if not np.isfinite(anchor) or anchor < 1:
        raise ValueError("Unusable calibration")
    result = {
        "start": rnd(anchor),
        "min": rnd(x.min()),
        "brightest": rnd(x.max()),
        "jump_ticks": int((np.abs(np.diff(x)) > 0.15 * anchor).sum()),
    }
    for name, ratio in (("dark", 0.5), ("black", 0.1)):
        ix = x < ratio * anchor
        lengths = [int(b - a) for a, b in spans(ix)]
        if sum(lengths) != ix.sum():
            raise RuntimeError("Excursion mismatch")
        result[name + "_events"] = len(lengths)
        result[name + "_ticks"] = sum(lengths)
        result[name + "_max_ticks"] = max(lengths, default=0)
        result[name + "_first"] = int(ix.argmax()) if ix.any() else ""
    return result


def blocks(root, job):
    src = Path(root) / job
    status = json.loads((src / "complete.json").read_text())
    trace = list(map(json.loads, (src / "blocks.jsonl").read_text().splitlines()))
    n = count(1800)
    if (
        status["samples"] != n
        or len(trace) != n
        or status["ticks"] != 32 * n
        or [r["i"] for r in trace] != list(range(n))
        or len({r["sha"] for r in trace}) != status["unique"]
    ):
        raise ValueError("Incomplete long session")
    ms = np.asarray([r["ms"] for r in trace])
    memory = np.asarray([r["active"] for r in trace])
    x = np.asarray([r["light"] for r in trace])
    if (
        x.shape != (n, 32)
        or not np.isfinite(x).all()
        or not np.isfinite(ms).all()
        or (ms <= 0).any()
    ):
        raise ValueError("Invalid statistics")
    # A half-frame deadline applies only if this renderer publishes that half.
    is_split = trace[0]["method"] == "fast"
    late = None
    if is_split:
        half = np.asarray([[r["front"], r["back"]] for r in trace])
        if not np.allclose(half.sum(1), ms) or not (half > 0).all():
            raise ValueError("Packet measurements do not add up")
        late = int((half > 640).sum())
    data = {
        "job": job,
        "frames": 32 * n,
        "unique_blocks": status["unique"],
        "frozen": status["frozen"],
        "split": int(is_split),
        "packet_late": late,
        "block_late": int((ms > 1280).sum()),
        "median": rnd(np.median(ms)),
        "p95": rnd(np.quantile(ms, 0.95)),
        "max": rnd(ms.max()),
        "active_gib": rnd(memory.max() / 2**30),
        "late_minus_warm_mib": rnd(
            (np.median(memory[-100:]) - np.median(memory[25:125])) / 2**20
        ),
        "light_med": rnd(np.median(x)),
    }
    data.update(excursions(x))
    delta = np.abs(np.diff(x.ravel()))
    which = np.arange(1, x.size)
    for label, idx in (
        ("seam", which % 32 == 0),
        ("half", which % 32 == 16),
        ("inside", which % 16 != 0),
    ):
        data[label + "_step95"] = rnd(np.quantile(delta[idx], 0.95))
    return data


def analyze(root, name):
    folder = Path(root) / ("drift" + name)
    job = "long" + name
    return blocks(root, job), list(series(job, read(folder / (job + ".csv"))))
