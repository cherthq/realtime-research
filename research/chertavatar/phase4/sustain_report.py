"""Continuous replay. Thermal stops count as failures, never valid rates."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .sustain import CHECK, PERIOD, SIZES, STEP, TICKS


def export(root):
    pcm = None
    logs = []
    scores = []
    for job, (width, height) in SIZES.items():
        run = finished(root, job)
        a = pd.DataFrame(rows(root / job, "deadlines.jsonl"))
        n = run["observed"]
        stats = run["work"]
        if pcm is None:
            pcm = run["pcm"]
        if not (
            run["job"] == job
            and run["size"] == [width, height]
            and len(a) == n
            and len(pcm) == 64
            and run["pcm"] == pcm
            and run["shift"] == 3
            and run["key"] == "case-1-call07"
            and not run["graph"]["eager"]
            and stats["bytes"] == (n + 2) * 32 * width * height * 3
            and stats["snapshots"]["issued"]
            == stats["snapshots"]["expired"]
            == n // 2 + 1
            and stats["layout"]["verified"] > 0
            and stats["layout"]["fused"] > 0
            and not stats["layout"].get("fallback", 0)
        ):
            raise ValueError("Unidentified stream or renderer")
        control = "rastersplit" if width == 768 else "confirm" + str(width)
        (base,) = (
            x
            for x in rows(root / control, "clips.jsonl", "clips")
            if x["key"] == run["key"] and x["shift"] == 3
        )
        if not (
            base["first_ticks"] == 23
            and len(base["ms"]) * STEP == CHECK
            and (base["offset"], base["seed"]) == (run["offset"], run["seed"])
            and base["method"] == ("released" if width == 768 else "layout")
        ):
            raise ValueError("Incorrect sustained control")
        scores.append(
            {
                "job": job,
                "width": width,
                "height": height,
                "n": n,
                "peak": run["peak"],
                "prime": run["prime"],
                "sw": run["thermal_us"]["SW"],
                "hw": run["thermal_us"]["HW"],
                "match": run["checksum"] == base["full_sha"],
            }
        )
        logs.append(a.assign(job=job))
    return {
        "sustained_jobs": pd.DataFrame(scores),
        "sustained_calls": pd.concat(logs, ignore_index=True),
    }


def summarize(r, t):
    limit = TICKS // STEP
    if not (
        (r.width, r.height) == SIZES[r.job]
        and len(t) == r.n
        and 0 < r.n <= limit
        and r.n % 16 == 0
        and r.hw >= 0
        and r.sw >= 0
        and (r.n == limit or (r.hw + r.sw) > 0)
        and np.array_equal(t.tick, np.arange(r.n) * STEP)
        and np.isfinite(t[["start", "end", "service"]]).all().all()
        and np.isfinite([r.hw, r.sw, r.prime, r.peak]).all()
        and min(r.prime, r.peak) > 0
        and r.match in (True, False)
        and t.service.gt(0).all()
        and (t.start >= t.tick * 40 - 0.1).all()
        and (t.end >= t.start + t.service - 0.001).all()
        and (t.start.iloc[1:].values >= t.end.iloc[:-1].values).all()
    ):
        raise ValueError("Missed or misordered sustained observations")
    clean = bool(r.hw + r.sw == 0)
    deadline = t.end - t.tick * 40
    late = int((deadline > PERIOD).sum())
    return {
        "job": r.job,
        "n": r.n,
        "rgb": r.match,
        "clean": clean,
        "rate": STEP * 1000 / t.service.mean() if clean else np.nan,
        "p95": deadline.quantile(0.95) if clean else np.nan,
        "max": deadline.max() if clean else np.nan,
        "late": late if clean else np.nan,
        "passes": bool(clean and r.match and not late),
    }


def check(load):
    meta, t = load("sustained_jobs"), load("sustained_calls")
    cohort(meta, job=SIZES)
    if set(t.job) != set(SIZES):
        raise ValueError("Wrong sustained jobs")
    return pd.DataFrame(
        [summarize(r, t[t.job == r.job]) for r in meta.itertuples()]
    ).set_index("job")
