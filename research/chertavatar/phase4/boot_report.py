"""Reconcile setup with the original uninterrupted trajectories."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from . import boot, trajectory


def export(root):
    ready = []
    fresh = []
    for job, (base, method, _) in boot.SOURCES.items():
        d = finished(root, job, thermal=True)
        c = json.loads((root / job / "conditions.json").read_text())
        b = json.loads((root / base / "conditions.json").read_text())
        people, _, seed = trajectory.roster(base)
        if not (
            d["job"] == job
            and c["run"] == job
            and d["source"] == base
            and d["key"] == people[0]
            and d["seed"] == seed
            and d["n"] == boot.TRIALS
            and not d["release"]
            and set(d["stages"]) == set(boot.INTERVALS)
            and all(
                b[k] == c[k]
                for k in (
                    "base_sha",
                    "adapter_sha",
                    "upstream_module_sha",
                    "worker_sha",
                )
            )
        ):
            raise ValueError("Changed startup experiment")
        (ref,) = [
            r["sha"]
            for r in rows(root / base, "blocks.jsonl")
            if r["method"] == method and r["portrait"] == people[0] and r["i"] == 0
        ]
        for record in rows(root / job, "service.jsonl", "n"):
            if record.pop("sha") != ref:
                raise ValueError("Startup replay changed pixels")
            fresh.append(dict(job=job, **record))
        ready.append(
            {
                "job": job,
                **d["stages"],
                "backend": 1000 * c["hardware_load_seconds"],
                "original": 1000 * b["hardware_load_seconds"],
            }
        )
    return {"boot_cost": pd.DataFrame(ready), "boot_repeat": pd.DataFrame(fresh)}


def check(cost, reps):
    cohort(cost, job=boot.SOURCES)
    cohort(reps, job=boot.SOURCES, i=range(boot.TRIALS))
    numeric = cost.drop(columns="job")
    data = reps[["first", "total", "wall"]]
    if not (
        np.isfinite(data).all().all()
        and np.isfinite(numeric).all().all()
        and (data > 0).all().all()
        and (numeric > 0).all().all()
        and (cost.load >= cost.backend).all()
        and (reps.wall + 0.002 >= reps.total).all()
        and (reps["first"] <= reps.total).all()
        and (reps["first"].eq(reps.total) == reps.job.ne("open16")).all()
    ):
        raise ValueError("Missing time or sum of parts exceeds the elapsed time")
    before = cost.set_index("job").loc[:, list(boot.INTERVALS)].sum(axis=1)
    cold = reps[reps.i == 0].set_index("job").drop(columns="i")
    repeat = reps[reps.i > 0].groupby("job")[["first", "total", "wall"]].median()
    return (
        cost.set_index("job")
        .assign(prep=before)
        .join(cold.add_prefix("cold_"))
        .join(repeat.add_prefix("repeat_"))
    )
