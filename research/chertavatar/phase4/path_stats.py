"""Does a low-curvature translation fit the measured motion after a cut?"""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from .repair import CASES, ID, LATE
from .rigid import position_solver
from .tangent import follow_through

RADIUS = 2.0


def extract(root):
    return pd.DataFrame(rows(root / "pathflow", "flow.jsonl", "rows"))


def spans(position, drop):
    # follow_through uses adjacent played frames, including 2-tick steps.
    data = []
    previous = position[0]
    for i, current in enumerate(position):
        if i + 6 != drop:
            diff = (current - previous).tolist()
            data.append((i + 6, None, [None, None, diff]))
            previous = current
    values = follow_through(data)
    return {
        **{k: v for k, v in values.items() if "_next" not in k},
        "entry": np.linalg.norm(position[2] - position[1]),
        "floor8": max(
            np.linalg.norm(position[7] - position[1]) / 6,
            np.linalg.norm(position[8] - position[7]),
        ),
        "travel": sum(np.linalg.norm(x[2][2]) for x in data[2:]),
    }


def smooth(position, weight, velocity=0.0):
    """Only edit the first five points of each disjoint new interval."""
    if position.shape != (17, 2):
        raise ValueError("Use two joined paths of nine positions")
    corrected = position.copy()
    peaks = []
    for j in (0, 8):
        span = position[j : j + 9]
        d = position_solver(weight, velocity) @ span
        if velocity:
            d *= np.clip(np.linalg.norm(np.diff(span, axis=0), axis=1).max() - 1, 0, 1)
        dist = np.linalg.norm(d, axis=1)
        corrected[j + 2 : j + 7] += d / np.maximum(1, dist[:, None] / RADIUS)
        peaks.append(dist.max())
    return corrected, max(peaks)


def audit(movements):
    if not (
        set(movements.job) == {"cutpath", "cutlate"}
        and movements.points.ge(6).all()
        and np.isfinite(movements.select_dtypes("number")).all().all()
    ):
        raise ValueError("Missing motion")
    checks = []
    for job, x in movements.groupby("job"):
        late = job == "cutlate"
        cohort(
            x,
            key=LATE if late else CASES,
            index=[0, 1],
            phase=[0, 16],
            method=["original", "repair", "lipPath"],
            tick=range(6, 23),
        )
        if (
            not x[x.tick.le(7)]
            .groupby([*ID, "tick"])[["dx", "dy"]]
            .nunique()
            .eq(1)
            .all()
            .all()
        ):
            raise ValueError("Committed velocity changed")
        for (*_, phase, method), g in x.groupby([*ID, "method"]):
            pos = g.sort_values("tick")[["dx", "dy"]].to_numpy().cumsum(axis=0)
            drop = 3 if not phase else (12 if late else 19)
            for name, w in [(method, 0)] + (
                [("unit", 1), ("strong", 4), ("position", 1)]
                if method == "repair"
                else []
            ):
                y, peak = smooth(pos, w, 4 if name == "position" else 0)
                checks.append(
                    {
                        "job": job,
                        "method": name,
                        "limit": int(peak > RADIUS),
                        "peak": peak,
                        **spans(y, drop),
                    }
                )
    z = pd.DataFrame(checks).groupby(["job", "method"])
    stats = z[
        ["entry", "floor8", "speed8", "speed16", "accel8", "accel16", "peak"]
    ].quantile(0.95)
    stats["distance"] = z.travel.median()
    stats["limit"] = z.limit.sum()
    return stats


def actual(root):
    d = pd.concat(
        [
            pd.DataFrame(rows(root / job, "checks.jsonl", "rows"))
            for job in ("pathwire-sc", "planarwire-sc")
        ],
        ignore_index=True,
    )
    if set(d.job) != {"cutpath", "cutlate"}:
        raise ValueError("Missing panel")
    return d


def readout_rows(x, ref, job):
    """Separate measured CPU service added to each corresponding stored GPU cost."""
    from .repair import SCANS
    from .rigid import CAP

    if set(x.job) != {"cutpath", "cutlate"}:
        raise ValueError("Unexpected panel")
    d = x[x.job.eq(job)].copy()
    cohort(
        d,
        key=LATE if job == "cutlate" else CASES,
        index=[0, 1],
        phase=[0, 16],
        panel=SCANS,
        method=["bend", "position", "hybrid", "stepPose"],
    )
    d["source"] = d.method.map(
        {
            "bend": "repair",
            "position": "repair",
            "hybrid": "lipPath",
            "stepPose": "smallSlope",
        }
    )
    matching = ref[ref.method.isin(["repair", "lipPath", "smallSlope"])][
        [*ID, "panel", "method", "elapsed", "tick", "prior"]
    ]
    d = d.merge(
        matching.rename(columns={"method": "source"}),
        on=[*ID, "panel", "source", "tick"],
        suffixes=("", "_control"),
        how="left",
        validate="many_to_one",
    )
    if not (
        np.isfinite(d.select_dtypes("number")).all().all()
        and d.preserved.eq(True).all()
        and d.reproduced.eq(True).all()
        and d[["service8", "service16", "detail", "softest", "total_move", "size"]]
        .gt(0)
        .all()
        .all()
        and d.softest.le(d.detail).all()
        and d.groupby([*ID, "method"])[
            ["service8", "service16", "ok8", "ok16", "size", "moved8", "moved16"]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
        and np.allclose(d.prior_control, d.prior, rtol=1.0e-6, atol=1.0e-7)
        and np.allclose(d.elapsed, d.suffix)
        and all(
            d[f"moved{t}"].between(0, CAP + 1.0e-6).all()
            and (d[f"ok{t}"] | d[f"moved{t}"].eq(0)).all()
            for t in (8, 16)
        )
    ):
        raise ValueError("Unverified output motion")
    return d.assign(elapsed=d.elapsed + d.service8)


def pool_work(root):
    return pd.DataFrame(rows(root / "planar", "timings.jsonl"))


def check_pool(d):
    cohort(
        d,
        key=[*CASES, *LATE],
        index=[0, 1],
        phase=[0, 16],
        repeat=range(3),
        method=["interleaved", "planar"],
        tick=[8, 16],
    )
    if not (
        np.isfinite(d.ms).all()
        and d.ms.gt(0).all()
        and d.exact.eq(True).all()
        and d.groupby([*ID, "tick"])[["active", "ok"]].nunique().eq(1).all().all()
    ):
        raise ValueError("Lost output identity or changed intervention")
    pair = d.pivot(
        index=[*ID, "repeat", "tick", "active"], columns="method", values="ms"
    )
    pair["ratio"] = pair.interleaved / pair.planar
    summary = pair.groupby("tick").quantile([0.5, 0.95])
    return summary
