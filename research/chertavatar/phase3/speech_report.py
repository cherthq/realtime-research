"""Check all audio, video and delay conditions before exporting sync summaries."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows

from .panels import ID, validated
from .score_phonetic import CHECKS, MODEL, PANELS, WEIGHT

SAMPLES = {1: 28, 2: 24, 3: 20, 4: 25}


def trial(root, job):
    path = root / ("ph-" + job)
    done = json.loads((path / "complete.json").read_text())
    if done["model"] != MODEL or done["weights"] != WEIGHT or done["source"] != job:
        raise ValueError("Unknown synchronization probe")
    q = pd.DataFrame(rows(path, "speech.jsonl", "rows"))
    if job == "reference":
        return q
    clips = pd.DataFrame(validated(root, job))
    clips = clips[clips.method.isin(CHECKS[job])]
    cases = clips.set_index(ID).digest.sort_index()
    if not q.set_index(ID).digest.sort_index().equals(cases):
        raise ValueError("Wrong RGB input to the speech probe")
    return q.drop(columns="digest").assign(
        job=job, case=q.key.str.split("-").str[1].astype(int)
    )


def table(root, cohort):
    ref = trial(root, "reference")
    syn = pd.concat([trial(root, job) for job in PANELS], ignore_index=True)
    verify(ref, syn, cohort)
    return {"speech_controls": ref, "speech_alignment": syn}


def verify(ref, syn, cohort):
    cohort(ref, case=list(SAMPLES), insert_ms=[-120, 0, 120])
    if (
        not ref.lag_ms.sub(ref.insert_ms)
        .eq(ref.case.map({1: 0, 2: 0, 3: 0, 4: 40}))
        .all()
    ):
        raise ValueError("Did not detect known delays on all four recordings")
    if set(syn.job) != set(PANELS):
        raise ValueError("Missing or unknown speech panel")
    for job, arms in PANELS.items():
        d = syn[syn.job == job]
        cohort(
            d,
            key=[
                f"case-{i}-{p}"
                for i in ([1] if job in ("sinkpair", "ceiling") else SAMPLES)
                for p in ("call02", "call07")
            ],
            method=arms,
            shift=[4, 13, 20, 29]
            if job == "recheck"
            else [0, 8, 16, 24]
            if job in ("final", "stack", "sinkpair", "wide6", "ceiling")
            else [2, 11, 18, 27],
        )
        if not d.key.str.split("-").str[1].astype(int).eq(d.case).all():
            raise ValueError("Incorrect speech labels")
    for d in (ref, syn):
        if not (
            np.isfinite(d[["distance", "best", "separation"]]).all().all()
            and d.best.gt(0).all()
            and d.distance.ge(d.best).all()
            and d.separation.ge(0).all()
            and d.windows.eq(d.case.map(SAMPLES)).all()
            and d.lag_ms.isin(range(-240, 241, 40)).all()
            and d[d.lag_ms == 0].distance.eq(d[d.lag_ms == 0].best).all()
        ):
            raise ValueError("Invalid synchronization metadata")
