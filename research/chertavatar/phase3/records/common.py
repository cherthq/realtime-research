"""Paired input and clock checks shared by several experiment families."""

import itertools
import json

import pandas as pd

from phase2 import analyze

from .. import panels, report

KEY = report.ID


SUBJECTS = [
    "call02",
    "call07",
    "call08",
    "call10",
    "call03",
    "call04",
    "call06",
    "call09",
]


def cohort(frame, **levels):
    """Validate all intended cells even when an entire group was omitted."""
    actual = frame[list(levels)].itertuples(index=False, name=None)
    if sorted(actual) != sorted(itertools.product(*levels.values())):
        raise ValueError("Unexpected cohort for " + ", ".join(levels))


def finished(root, job, *, thermal=False):
    done = json.loads((root / job / "complete.json").read_text())
    if thermal and done.get("thermal_us") != {"HW": 0, "SW": 0}:
        raise ValueError(f"Missing clean thermal record for {job}")
    return done


def pairing(root, job):
    """Validate timing rows against enumerated input, output and RNG snapshots."""
    c = pd.DataFrame(panels.validated(root, job))
    if c.groupby(report.KEYS).noise_sha.nunique().max() != 1:
        raise ValueError("Incompatible streams")
    p = pd.DataFrame(analyze.rows(root / job, "packets.jsonl"))
    if (
        p.groupby(KEY, sort=True).ms.apply(list).to_dict()
        != c.set_index(KEY).ms.to_dict()
    ):
        raise ValueError("Different timing and clip cohorts")
    return (
        report.timings(c.assign(peak_gib=c.peak / 2**30), p)
        .reset_index()
        .assign(job=job)
    )
