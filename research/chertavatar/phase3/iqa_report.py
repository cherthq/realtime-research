"""Paired technical image-quality scores with fixed input coverage."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2 import analyze

from . import panels, score_iqa

STUDIO = ("call02",)
BRICK = ("call07",)
ALL = ("call02", "call03", "call04", "call06", "call07", "call08", "call09", "call10")
STATIC = ("cue", "balance", "portrait")
LOCK = ("balance", "fixed", "gentle", "follow", "trigger")
JOINT = ("balance", "joint")


def design(job):
    if job in score_iqa.CROPS:
        cases = [r["key"] for r in json.loads(panels.CASES.read_text())]
        methods = {
            "final": "native checkpoint exact match band balance",
            "refine": "balance cubic5 mixed5 tempo5",
            "texture": "balance cubic5 mixed5 tempo5 strength5",
            "panel": "native match balance cubic5 mixed5",
            "wide5": "native match trimmed balance trimtrack",
            "wide6": "native balance joint",
            "ceiling": "native balance trimmed",
            "stack": "native exact balance tracked joint",
            "sinkpair": "balance ambient isolated",
            "voicehold": "hold0 hold4",
            "lips": "lip0 lipSoft lipFull lipPast lipAbove",
        }
        if job not in {"final", "stack", "voicehold", "wide6"}:
            cases = cases[:2]
        shifts = [2, 11, 18, 27] if job == "voicehold" else [0, 8, 16, 24]
        return cases, shifts, methods[job].split(), ["clip"], [512, 640], [8]
    records = {
        "face": (ALL, STATIC, 24),
        "track": (ALL, ("balance", "tracked"), 24),
        "polish": (ALL, ("balance", "fp32", "shrink"), 24),
        "field": (ALL, ("balance", "field", "subpixel"), 24),
        "marathon": (BRICK, STATIC, 240),
        "longface": (STUDIO, STATIC, 240),
        "highcast": (STUDIO, ("balance", "cast5"), 240),
        "steady": (STUDIO, JOINT, 469),
        "steady2": (BRICK, JOINT, 469),
        "rest": (
            STUDIO,
            (
                "balance",
                "hold20",
                "hold50",
                "calmAll",
                "calmEarly",
                "calmMid",
                "calmLate",
            ),
            48,
        ),
        "view": (STUDIO, ("balance", "project", "settle", "above"), 48),
        "listener": (STUDIO, LOCK, 48),
        "listener2": (BRICK, LOCK, 48),
    }
    keys, arms, n = records[job]
    return keys, [0], arms, [name for name, _ in score_iqa.indices(n)], [512], [16]


def verify(result, groups=None):
    jobs = set(
        itertools.chain.from_iterable(
            score_iqa.PANELS[g] for g in (groups or score_iqa.PANELS)
        )
    )
    if set(result.job) != jobs:
        raise ValueError("Unexpected IQA run")
    for job in jobs:
        x = result.loc[result.job == job]
        cells = x[["key", "shift", "method", "panel", "width", "n"]]
        if sorted(cells.itertuples(index=False, name=None)) != sorted(
            itertools.product(*design(job))
        ):
            raise ValueError("Incomplete technical image samples for " + job)
    if (
        not np.isfinite(result[["mean", "minimum", "spread"]].to_numpy()).all()
        or (result.minimum > result["mean"] + 1.0e-4).any()
        or (result.spread < 0).any()
    ):
        raise ValueError("Invalid image score")


def table(root, groups=None):
    frames = []
    for group in groups or score_iqa.PANELS:
        name = "iq-" + group
        record = json.loads((root / name / "complete.json").read_text())
        x = pd.DataFrame(analyze.rows(root / name, "technical.jsonl"))
        if (
            record["rows"] != len(x)
            or record["weights"] != score_iqa.SHA
            or record["torch"] != "2.7.1+cpu"
            or tuple(record["jobs"]) != score_iqa.PANELS[group]
        ):
            raise ValueError("Inconsistent KonIQ checkpoint or row count")
        verify(x, (group,))
        frames.append(x)
    return pd.concat(frames, ignore_index=True)
