"""Audit the isolated, held-voice VAE edit with the common paired screens."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import panels, report, speech_report
from phase3.records import speech
from phase3.records.common import KEY, cohort, finished, pairing

from . import efficiency, episodes
from .display_code import METHODS, SEED_OFFSET
from .natural import CASES, OFFSETS

JOB = "gapcode"
PAIR = ["key", "shift"]


def export(root):
    p = root / JOB
    spec = json.loads((p / "protocol.json").read_text())
    meta = finished(root, JOB, thermal=True)
    cases = json.loads(
        (Path(__file__).parent.parent / "replay" / "cases.json").read_text()
    )
    reference = {x["key"]: x for x in cases}
    checks = pd.DataFrame(rows(p, "observations.jsonl"))
    cohort(checks, key=CASES)
    decisions = pd.DataFrame(rows(p, "decisions.jsonl"))
    cohort(decisions, key=CASES, shift=OFFSETS, method=METHODS)
    records = pd.DataFrame(panels.validated(root, JOB))
    indexed = records.set_index(KEY).sort_index()
    counts = pd.DataFrame(rows(p, "packets.jsonl")).groupby(KEY).size()
    if not (
        len(records) == meta["clips"] == len(decisions)
        and not meta["graphs"]["eager"]
        and tuple(spec["methods"]) == METHODS
        and spec["seed_offset"] == SEED_OFFSET
        and spec["cue_cache"]
        and not spec["freeze_text"]
        and spec["family"] == JOB
        and not meta["release"]
        and all(k.exclude == reference[k.key]["pcm_sha"] for k in checks.itertuples())
        and all(
            r.seed == reference[r.key]["seed"] + SEED_OFFSET
            and r.offset == reference[r.key]["offset"] + r.shift
            for r in records.itertuples()
        )
        and decisions.set_index(KEY).events.str.len().sort_index().equals(counts)
        and decisions.events.map(
            lambda h: all(type(t) is int and 0 <= t <= 3 for t in h)
        ).all()
        and decisions.groupby(PAIR)
        .events.agg(lambda x: len(set(map(tuple, x))))
        .eq(1)
        .all()
    ):
        raise ValueError("Missing common cues, held voice, seeds or packet decisions")
    events = decisions[KEY].assign(
        edits=decisions.events.map(lambda y: sum(t.bit_count() for t in y)),
        steps=decisions.events.str.len(),
    )
    same = indexed.full_sha.eq(
        indexed.xs("joint", level="method")
        .full_sha.reindex(indexed.index.droplevel("method"))
        .to_numpy()
    )
    data, _, bounds = report.comparison(root, JOB, control="joint")
    with patch.dict(speech_report.CHECKS, {JOB: METHODS}):
        av = speech_report.trial(root, JOB)
    joined = efficiency.merge(
        data,
        bounds,
        speech.articulation(root, JOB),
        av,
        efficiency.technical(root, JOB),
    )
    joined = joined.merge(events, on=KEY, validate="1:1")
    joined = joined.merge(
        same.rename("same_full").reset_index(), on=KEY, validate="1:1"
    )
    return {"gap_cases": joined, "gap_speed": pairing(root, JOB)}


def check(t, speed, raw):
    cohort(t, method=METHODS, key=CASES, shift=OFFSETS)
    cohort(speed, method=METHODS)
    episodes.inspect(raw, t, JOB)
    if not (
        np.isfinite(t.select_dtypes("number")).all().all()
        and np.isfinite(speed.select_dtypes("number")).all().all()
        and speed.blocks.nunique() == 1
        and speed.blocks.iloc[0] * 2 == t[t.method.eq("joint")].steps.sum()
        and t[["same_rng", "same_state"]].all().all()
        and t.edits.eq(0).eq(t.key.str.startswith("case-4-")).all()
        and t.same_full.eq(t.edits.eq(0) | t.method.eq("joint")).all()
        and t.groupby(PAIR)[["edits", "steps", "stress"]].nunique().eq(1).all().all()
        and t.missing.eq(0).all()
    ):
        raise ValueError("Untouched stream differs, or packet or state mismatch")
    quiet = raw[raw.job.eq(JOB)]
    controls = ("joint", "scrambled")
    tail = quiet.groupby(["threshold", "method"]).long_ms.sum().unstack()
    eligible = np.array([0.065, episodes.TH, 0.095])
    level = quiet[quiet.threshold.eq(episodes.TH)]
    portraits = level.groupby([level.key.str[-6:], "method"]).long_ms.sum().unstack()

    def wins(table):
        return table.gapDown.lt(table.joint) & table.gapDown.lt(table.scrambled)

    passes = (
        tail.loc[episodes.TH, "gapDown"]
        <= 0.75 * tail.loc[episodes.TH, list(controls)].min()
        and wins(tail.loc[eligible]).all()
        and wins(portraits).all()
    )
    output = []
    clock = speed.set_index("method")
    for stress, part in t.groupby("stress"):
        grouped = {m: u.set_index(PAIR).sort_index() for m, u in part.groupby("method")}
        base = grouped["joint"]
        for m, u in grouped.items():
            delta = {
                k: float(u[k].median() / base[k].median())
                for k in ("head", "shoulder", "excursion", "max9", "luma_step_p95")
            }
            quality = (u.technical - base.technical).median()
            sync = u.lag_ms.abs().mean() - base.lag_ms.abs().mean()
            excess = int((u.missed_active > base.missed_active).sum())
            timing = clock.loc[m, "p95"] / clock.loc["joint", "p95"]
            output.append(
                dict(
                    stress=stress,
                    method=m,
                    **delta,
                    extra_misses=excess,
                    quality=quality,
                    sync_delta=sync,
                    p95_ratio=timing,
                    guards=bool(
                        not excess
                        and quality >= -0.5
                        and sync <= 10
                        and timing <= 1.05
                        and not clock.loc[m, "late"]
                        and all(
                            0.90 <= delta[k] <= 1.15
                            for k in ("head", "shoulder", "excursion")
                        )
                        and max(delta["max9"], delta["luma_step_p95"]) <= 1.05
                    ),
                )
            )
    table = pd.DataFrame(output)
    return (
        tail,
        portraits,
        table,
        bool(passes and table.loc[table.method.eq("gapDown"), "guards"].all()),
    )
