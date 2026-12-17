"""Timing sensitivity using measured packet arrivals and assumed service times.

An offline oracle over a finite schedule. It knows future arrivals and timing
in order to find the earliest feasible *uninterrupted* start. It neither
predicts a production service percentile nor implements a playback policy.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

N = {"math": 30, "answer": 160, "search": 118}
LEAD = {"math": 40, "answer": 80, "search": 100}
SHAPES = {
    (32,): ("packed512", "native"),
    (16, 16): ("packed512", "joint"),
    (8, 8, 8, 8): ("qfill", "qDraft"),
}
CONFIG = {
    # First possible cut, packet width, maximum quiet prefix, audio lookahead.
    "native": (32, 32, 0, 7),
    "joint": (16, 16, 0, 7),
    "lead": (16, 16, 8, 7),
    "full": (16, 16, 15, 7),
    "lead3": (16, 16, 8, 3),
    "lead0": (16, 16, 8, 0),
    "split": (16, 8, 0, 7),
    "start8": (8, 8, 0, 7),
    "quarter": (8, 8, 0, 7),
    "initial0": (16, 16, 0, 0),
    "look3": (16, 16, 0, 3),
    "look0": (16, 16, 0, 0),
}


def export(root):
    parts = []
    for shape, (job, method) in SHAPES.items():
        finished(root, job, thermal=True)
        clips = rows(root / job, "clips.jsonl", "clips")
        observations = [
            np.array(d["ms"]).reshape(-1, len(shape))
            for d in clips
            if d["method"] == method
        ]
        for b, block in enumerate(np.vstack(observations)):
            for i, t in enumerate(block):
                parts.append(
                    {"ticks": shape[0], "block": b, "offset": shape[0] * i, "ms": t}
                )
    return {
        "availability": pd.DataFrame(rows(root / "receipts", "ticks.jsonl", "rows")),
        "service": pd.DataFrame(parts),
    }


@dataclass(frozen=True)
class Plan:
    earliest: float
    uninterrupted: float
    last: int
    busy: float


def earliest(arrivals, service, name, phase, pad, *, configs=CONFIG):
    """Time relative to marked end of caller audio, excluding network and codec.

    phase is the offset within a 32-tick native group. fit each half/quarter in
    acquisition order on one GPU. No prediction. Finishing a recorded response
    releases the final partial packet with real padding as in the original path.
    """
    grid, width, limit, look = configs[name]
    if not (0 <= phase < 32 and phase % grid == 0 and 0 <= pad <= limit):
        raise ValueError("Invalid cut, pad or method")
    done = 0.0
    latest = 0.0
    last = 0
    sent = 0
    busy = 0.0
    while sent - pad < len(arrivals):
        pos = (sent + phase) % 32
        if name in ("split", "start8") and sent and pos % 16 == 0:
            width = 16
        right = look[pos // 8] if isinstance(look, tuple) else look
        needed = min(len(arrivals), sent + width + right - pad)
        cost = service[width, pos]
        start = max(done, arrivals[needed - 1])
        done = start + cost
        busy += cost
        # More than the initial short packet can constrain playout.
        bound = done - 40 * (sent - pad)
        if sent == 0:
            first = bound
            if name == "initial0":
                look = 7
        if bound > latest:
            latest, last = bound, sent
        sent += width
    return Plan(first, latest, last, busy)


def validate(a, s, *, sizes=((32, 158), (16, 158), (8, 44))):
    if not (
        set(a["case"]) == set(N)
        and a.matches.eq(8).all()
        and set(s.ticks) == {w for w, _ in sizes}
        and all(np.isfinite(q.ms).all() and q.ms.gt(0).all() for q in [a, s])
    ):
        raise ValueError("Missing private source or invalid timings")
    for name, n in N.items():
        x = a[a["case"] == name]
        if list(x.tick) != list(range(1, n + 1)) or not x.ms.is_monotonic_increasing:
            raise ValueError("Missing or out of order samples")
    for w, n in sizes:
        cohort(s[s.ticks.eq(w)], block=range(n), offset=range(0, 32, w))


def solve(a, s, *, cost_fraction=1.0, methods=None, configs=CONFIG, sizes=None):
    """Keep arrivals, cut points and delivery fixed when scaling GPU service."""
    if sizes is None:
        validate(a, s)
    else:
        validate(a, s, sizes=sizes)
    if not 0 <= cost_fraction <= 1:
        raise ValueError("Only faster service counterfactuals are supported")
    methods = configs if methods is None else {k: configs[k] for k in methods}
    results = []
    for q in (0.5, 0.95):
        service = (
            s.groupby(["ticks", "offset"]).ms.quantile(q) * cost_fraction
        ).to_dict()
        for name, (grid, _, limit, _) in methods.items():
            for case in N:
                arrivals = a.loc[a["case"].eq(case), "ms"].to_numpy()
                choices = [
                    (i, z, earliest(arrivals, service, name, i, z, configs=configs))
                    for i in range(0, 32, grid)
                    for z in range(limit + 1)
                ]
                for extra in (0, 160, 240):
                    for phase in range(0, 32, 4):
                        mark = 3640 + phase * 40

                        def edge(i, z, plan, mark=mark, extra=extra):
                            # The first 25-tick intro and then complete native groups.
                            first = 1000 + i * 40 + z * 40 - mark
                            return first + 1280 * np.ceil(
                                (plan.uninterrupted + extra - first) / 1280
                            )

                        i, z, best = min(
                            choices, key=lambda c: (edge(*c), c[2].busy, c[1])
                        )
                        results.append(
                            {
                                "case": case,
                                "method": name,
                                "phase": phase,
                                "service": int(q * 100),
                                "extra": extra,
                                "first": min(c.earliest for _, _, c in choices)
                                + extra
                                + LEAD[case],
                                "smooth": min(c.uninterrupted for _, _, c in choices)
                                + extra
                                + LEAD[case],
                                "grid": edge(i, z, best) + LEAD[case],
                                "pad": z,
                                "offset": i,
                                "critical": best.last,
                                "busy": best.busy,
                            }
                        )
    return pd.DataFrame(results)


def summarize(d):
    data = d.copy()
    if not (
        data["first"].le(data.smooth).all() and data.smooth.le(data.grid + 1e-7).all()
    ):
        raise ValueError("Presentation bound ordering failed")
    keys = ["case", "phase", "service", "extra"]
    data = data.join(
        data[data.method == "joint"].set_index(keys).grid.rename("ordinary"),
        on=keys,
        validate="m:1",
    )
    data["gain"] = data.ordinary - data.grid
    data["later"] = data.critical.ne(0)
    return (
        data.groupby(["service", "extra", "method"])
        .agg(
            first=("first", "median"),
            smooth=("smooth", "median"),
            grid=("grid", "median"),
            mean_gain=("gain", "mean"),
            earlier=("gain", lambda x: x.gt(0).sum()),
            later=("gain", lambda x: x.lt(0).sum()),
            following=("later", "sum"),
            busy=("busy", "median"),
        )
        .reset_index()
    )


def acceleration(arrivals, service, turns):
    """Scale every renderer invocation, including later packets on the critical path.

    'grid' is first sound in an optimistic schedule, not actual handset time.
    Brackets relative to sound were marked only for the same two intact replies.
    """
    base = turns[turns["mode"].eq("joint7")]
    cohort(base, case=N, phase=range(0, 32, 4))
    # Elapsed seconds converted to ms leave subtraction noise below 1 ns.
    # Compare on an integer nanosecond grid. Never round missing samples or gaps.
    labels = base[["answer_low", "answer_high"]].sub(base.delay, axis=0).round(6)
    annotated = ~base["case"].eq("search")
    if not (
        base.exact.eq(True).all()
        and base.gaps.eq(0).all()
        and base.leading.round(6).eq(base["case"].map(LEAD)).all()
        and labels.notna().eq(annotated, axis=0).all().all()
        and labels[annotated].ge(0).all().all()
        and labels[annotated].answer_high.ge(labels[annotated].answer_low).all()
        and labels.groupby(base["case"]).nunique(dropna=False).eq(1).all().all()
    ):
        raise ValueError("Changed answer labels or interrupted reference trace")
    bounds = labels.groupby(base["case"]).first()
    rows = []
    keys = ["method", "case", "service", "extra", "phase"]
    for fraction in (1.0, 0.5, 0.1, 0.01, 0.0):
        d = solve(arrivals, service, cost_fraction=fraction, methods=("joint", "lead"))
        rows.append(d[[*keys, "grid", "smooth", "critical"]].assign(fraction=fraction))
    times = pd.concat(rows, ignore_index=True)
    pivot = times.pivot(index=keys, columns="fraction", values="grid")
    floor = arrivals.groupby("case").ms.min().add(pd.Series(LEAD))
    if not (
        np.isfinite(pivot).all().all()
        and pivot.diff(axis=1).iloc[:, 1:].ge(-1e-6).all().all()
        and times.smooth.ge(times["case"].map(floor) + times.extra - 1e-6).all()
        and times.grid.ge(times.smooth - 1e-6).all()
    ):
        raise ValueError("Service bound violated")
    data = times.join(pivot[1.0].rename("ordinary"), on=keys, validate="m:1")
    data["saved"] = data.ordinary - data.grid
    data["limited_later"] = data.critical.ne(0)
    data["faster"] = data.saved.gt(1e-6)
    data["content_low"] = data.grid + data["case"].map(bounds.answer_low)
    data["content_high"] = data.grid + data["case"].map(bounds.answer_high)
    return (
        data.groupby(["method", "service", "extra", "fraction"], sort=True)
        .agg(
            median=("grid", "median"),
            continuous=("smooth", "median"),
            saved=("saved", "mean"),
            faster=("faster", "sum"),
            later_limit=("limited_later", "sum"),
            n_content=("content_low", "count"),
            content_lo=("content_low", "median"),
            content_hi=("content_high", "median"),
        )
        .reset_index()
    )
