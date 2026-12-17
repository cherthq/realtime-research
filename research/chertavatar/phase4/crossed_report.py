"""Paired sensitivity to recording and portrait on the short speech panel."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from . import general_report as g
from .crossed import SCHEDULE
from .generalization import DEVELOPMENT, PORTRAITS, SEED
from .solver_grid import VARIANTS

ARMS = ("base4", "base2", "joint", "hold28")
PAIRS = ["key", "shift"]
GROUP = [*PAIRS, "method"]
SHIFTS = [s for s, _ in SEED.values()]
PEOPLE = [p for p in PORTRAITS if p not in DEVELOPMENT]
COUNTS = ["duration80", "first80", "last80", "active_miss", "miss", "no_closure"]


def match_noise(root, job, original):
    """Frozen audio, paired draws, and a picture-level control across trials."""
    src = {
        r["key"]: r
        for r in rows(root / original, "clips.jsonl", "clips")
        if r["method"] == "joint"
    }
    common = ("seed", "shift", "offset", "block", "cut", "pause", "noise_sha")
    exact = ("digest", "full_sha", "latent_sha")
    for row in rows(root / job, "clips.jsonl", "clips"):
        ref = src[row["key"]]
        fields = (*common, *exact) if row["method"] == "joint" else common
        if any(row[k] != ref[k] for k in fields):
            raise ValueError("Changed split pixels, random stream or input")


def pack_body(h, arms=ARMS):
    """Remove a tick for all four settings if any tracker missed it."""
    pair = PAIRS + ["tick"]
    if (
        h.duplicated(GROUP + ["tick"]).any()
        or not h.groupby(pair).size().eq(len(arms)).all()
        or set(h.method) != set(arms)
    ):
        raise ValueError("Incomplete paired shoulder observations")
    eligible = h.groupby(pair)["new"].transform("count").eq(len(arms))
    return (
        h.assign(torso=h.new.where(eligible))
        .groupby(GROUP)
        .agg(
            torso=("torso", "median"),
            seen=("torso", "count"),
            tracked=("new", "count"),
            total=("new", "size"),
        )
        .reset_index()
    )


def adaptive_name(job, n):
    return VARIANTS[job][1] if job in VARIANTS else f"base{n}"


def export(root):
    scores, service, motion = [], [], []
    for job, (original, n, _) in SCHEDULE.items():
        match_noise(root, job, original)
        d, t = g.worksheet(root, job)
        z = g.body_steps(root, job)
        for dest, table in ((scores, d), (service, t), (motion, z)):
            dest.append(table.replace({"method": {"adaptive": f"base{n}"}}))
    trials = pd.concat(scores, ignore_index=True)
    body = pack_body(pd.concat(motion, ignore_index=True))
    clips = trials.merge(body, on=GROUP, how="outer", validate="1:1")
    return {
        "cross_turns": clips,
        "cross_service": pd.concat(service, ignore_index=True),
    }


def validate(d, t, *, arms=ARMS, schedule=SCHEDULE):
    roster = [f"case-{c}-{p}" for c in range(1, 5) for p in PORTRAITS]
    cohort(d, key=roster, shift=SHIFTS, method=arms)
    cohort(t, key=roster, shift=SHIFTS, method=arms, block=range(5))
    deadline = ~t.method.isin(("joint", "hold28"))
    ss = t[["front", "back"]]
    if not (
        set(d.job) == set(t.job) == set(schedule)
        and np.isfinite(ss).all().all()
        and ss.front.gt(0).all()
        and ss.back.ge(0).all()
        and ss.back.eq(0).eq(deadline).all()
        and d["first80"].eq(d.missed_active).all()
        and d.last80.eq(d.suppressed).all()
        and d["first80"].between(0, d.first_n).all()
        and d.last80.between(0, d.active_n).all()
        and d.active_miss.between(0, d.reference_n).all()
        and d.duration80.between(d.sustained * 160, d.above_ms).all()
        and d.false_open.between(0, d.quiet_n).all()
        and d.lag_ms.isin(range(-240, 241, 40)).all()
        and d.total.eq(d.flow_steps).all()
        and d.seen.between(0, d.tracked).all()
        and d.tracked.le(d.total).all()
        and d.torso.isna().eq(d.seen.eq(0)).all()
        and d.groupby(PAIRS)[
            ["seed", "total", "seen", "first_n", "active_n", "reference_n", "available"]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
        and np.isfinite(
            d[
                ["head", "excursion", "distance", "technical", "larger", "missing"]
                + COUNTS
            ]
        )
        .all()
        .all()
    ):
        raise ValueError("Invalid comparison, measurement or paired service")
    for job, (ref, n, methods) in schedule.items():
        shift, seed = SEED[ref]
        expected = {adaptive_name(job, n) if m == "adaptive" else m for m in methods}
        for f in d, t:
            arm = f.loc[f.job == job]
            if (
                set(arm.method) != expected
                or not arm["shift"].eq(shift).all()
                or len(arm) != 40 * len(expected) * (5 if f is t else 1)
            ):
                raise ValueError("Changed job")
        for item in d[d.job == job].itertuples():
            if item.seed != seed + int(item.key[5]) * 100 + int(item.key[-2:]):
                raise ValueError("Unmatched seed")
    t = t.assign(
        total=t.front + t.back,
        late=(
            t.front.gt(np.where(deadline, 1280, 640)).astype(int)
            + t.back.gt(640).astype(int)
        ),
    )
    return d.assign(person=d.key.str[-6:], case=d.key.str[5].astype(int)), t


def summarize(d, t, ref="base4", *, arms=ARMS):
    t = t[t.key.isin(d.key)]
    b = d[d.method == ref].set_index(PAIRS).sort_index()
    costs = t.groupby("method").agg(
        p50=("total", "median"),
        p95=("total", lambda x: x.quantile(0.95)),
        late=("late", "sum"),
    )
    lines = []
    for method, p in d.groupby("method"):
        a = p.set_index(PAIRS).sort_index()
        if not a.index.equals(b.index):
            raise ValueError("Different intended motion times")
        motion = (
            a[["head", "torso", "excursion"]] / b[["head", "torso", "excursion"]]
        ).median()
        tech = (a[["technical", "larger"]] - b[["technical", "larger"]]).median()
        speech = a[COUNTS].sum() - b[COUNTS].sum()
        cost = costs.loc[method]
        faster = (cost[["p50", "p95"]] <= costs.loc[ref, ["p50", "p95"]] * 0.75).all()
        delta = a.lag_ms.abs().mean() - b.lag_ms.abs().mean()
        relative = a.distance.mean() / b.distance.mean()
        decent = (
            len(a) > 0
            and a.missing.sum() == b.missing.sum() == 0
            and (a.seen > 0).all()
            and a.seen.sum() >= 0.95 * a.total.sum()
            and (b[["head", "torso", "excursion"]] > 0).all().all()
            and motion.between(0.90, 1.15).all()
            and tech.ge(-0.5).all()
            and delta <= 20
            and relative <= 1.02
            and (speech <= 0).all()
            and cost.late == 0
        )
        lines.append(
            {
                "method": method,
                "n": len(a),
                **cost.to_dict(),
                **motion.to_dict(),
                **tech.to_dict(),
                **speech.to_dict(),
                "lag_change": delta,
                "distance": relative,
                "coverage": a.seen.sum() / a.total.sum(),
                "missing": a.missing.sum(),
                "quality": bool(decent),
                "passes": bool(decent and faster),
            }
        )
    return pd.DataFrame(lines).set_index("method").loc[list(arms)]


def check(load):
    d, t = validate(load("cross_turns"), load("cross_service"))
    outside = d[d.person.isin(PEOPLE)]
    panels = {"all": d, "transfer": outside}
    panels.update({f"recording {i}": g for i, g in outside.groupby("case")})
    tables = pd.concat({name: summarize(g, t) for name, g in panels.items()})
    cue = pd.concat(
        {
            name: summarize(g, t, ref="joint").loc["hold28"]
            for name, g in panels.items()
        },
        axis=1,
    ).T
    leave = []
    for axis in ("case", "person"):
        for k in sorted(set(outside[axis])):
            trial = outside[outside[axis] != k]
            leave.append(summarize(trial, t).assign(without=axis, removed=k))
    return tables, cue, pd.concat(leave)
