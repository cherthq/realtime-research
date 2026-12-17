"""Do separated endpoints and contrast removal preserve the motion result?"""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import KEY, cohort, finished

from .natural import CASES, OFFSETS
from .span import SOURCE, SPANS, offsets

INDEX = ["job", *KEY]
READS = ["gray", "norm"]
PAIR = ["key", "shift"]
BY = ["job", "method", "dt"]


def export(root, *, job_name="span", source=None):
    source = SOURCE if source is None else source
    controls = {}
    for job, arms in source.items():
        base = root / (job + "-sc")
        for sample in rows(base, "metrics.jsonl", "clips"):
            if sample["method"] in arms:
                key = (job, *(sample[k] for k in KEY))
                controls[key] = sample
    trial = rows(root / job_name, "span.jsonl", "rows")
    if len(trial) != len(controls) or tuple(finished(root, job_name)["spans"]) != SPANS:
        raise ValueError("Wrong source count")
    output = []
    for record in trial:
        p = {k: record[k] for k in INDEX}
        item = controls.pop(tuple(p.values()))
        if any(record[k] != item[k] for k in ("digest", "offset")):
            raise ValueError("Recomputed span is not on the original movie")
        for t, dt, nl, nr, ng, raw, norm in record["steps"]:
            output.append(
                {
                    **p,
                    "offset": item["offset"],
                    "ticks": len(item["gaps"]),
                    "t": t,
                    "dt": dt,
                    "left": nl,
                    "right": nr,
                    "bg": ng,
                    "gray": raw,
                    "norm": norm,
                }
            )
    return pd.DataFrame(output)


def compare(data, *, source=None, control=("origin4", "adaptive"), phases=OFFSETS):
    source = SOURCE if source is None else source
    if set(data.job) != set(source):
        raise ValueError("Missing motion arm")
    for j, arms in source.items():
        cohort(
            data.loc[data.job == j, KEY].drop_duplicates(),
            key=CASES,
            shift=phases,
            method=arms,
        )
    if not data.groupby(PAIR)[["offset", "ticks"]].nunique().eq(1).all().all():
        raise ValueError("Clock shifted between arms")
    counts = data[["left", "right", "bg"]]
    complete = counts.min(axis=1).ge(6)
    if not (
        counts.ge(0).all().all()
        and (counts % 1).eq(0).all().all()
        and data[READS].notna().eq(complete, axis=0).all().all()
        and np.isfinite(data.loc[complete, READS]).all().all()
        and data.loc[complete, READS].ge(0).all().all()
    ):
        raise ValueError("Invalid track counts or drift")
    sizes = {1: 66, 2: 91, 3: 79, 4: 66}
    for (_, key, _, _), g in data.groupby(INDEX):
        n = sizes[int(key.split("-")[1])]
        offset = int(g.offset.iloc[0])
        expected = [
            (t, dt)
            for k, t in enumerate(offsets(offset, n))
            for dt in ((*SPANS, 0, -2) if k % 8 == 0 else SPANS)
        ]
        if (
            not g.ticks.eq(n).all()
            or not g.offset.eq(offset).all()
            or sorted(zip(g.t, g.dt, strict=True)) != sorted(expected)
        ):
            raise ValueError("Incomplete time grid")
    visible = (
        data.assign(valid=complete)
        .groupby(BY)
        .agg(
            seen=("valid", "sum"),
            pairs=("valid", "size"),
            coverage=("valid", "mean"),
            gray=("gray", "median"),
            norm=("norm", "median"),
        )
    )
    # Only the identical time indices observed in all arms may enter a ratio.
    pair = PAIR + ["t", "dt"]
    valid = complete.groupby([data[k] for k in pair]).transform("all")
    observed = data.loc[valid & data.dt.gt(0)].copy()
    observed[READS] = observed[READS].div(observed.dt, axis=0)
    rates = observed.groupby(BY + PAIR)[READS].mean()
    b = rates.loc[control]
    if len(b) != 64 or (b <= 0).any().any():
        raise ValueError("Unusable motion reference")
    comparisons = []
    for (job, method), s in rates.groupby(level=[0, 1]):
        ratio = s.droplevel([0, 1]) / b
        for dt, q in ratio.groupby(level="dt"):
            comparisons.append(
                {
                    "job": job,
                    "method": method,
                    "dt": dt,
                    "matched": len(q),
                    "fewer": int(q.norm.lt(1).sum()),
                    "higher": int(q.norm.gt(1).sum()),
                    "gray": q.gray.median(),
                    "norm": q.norm.median(),
                    "lower": q.norm.quantile(0.25),
                    "upper": q.norm.quantile(0.75),
                }
            )
    ratios = pd.DataFrame(comparisons).set_index(BY)
    ready = (
        visible.coverage.ge(0.95).all()
        and visible.loc[visible.index.get_level_values("dt") <= 0, "norm"]
        .lt(0.10)
        .all()
    )
    ratios["calibrated"] = ready
    ratios["deficit"] = ready & ratios.norm.lt(0.90).groupby(level=[0, 1]).transform(
        "all"
    )
    return visible, ratios
