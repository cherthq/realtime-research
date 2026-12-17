"""A paired rotary coordinate comparison on identical 640 noise draws."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished, pairing

from . import combined_report as layout
from . import cosine, grid
from .coupling_report import KEYS, measured
from .space import SCALES

JOB = "spatial640"
ARMS = tuple(SCALES)
BAND = "band640"


def screen(root, job):
    from phase3 import score_iqa

    proof = finished(root, job, thermal=True)
    details = proof["interventions"]
    meta = json.loads((root / job / "protocol.json").read_text())
    if not (
        proof["clips"] == details["checked"] == 64
        and not proof["graphs"]["eager"]
        and not proof["release"]
        and {key: tuple(x) for key, x in details["scales"].items()} == SCALES
        and tuple(meta["methods"]) == ARMS
        and meta["spatial"]
        and meta["couple"]
        and meta["width"] == 640
        and meta["height"] == 480
        and meta["seed_offset"] == 51889
        and meta.get("band", False) == (job == BAND)
    ):
        raise ValueError("Different intervention or display")
    earlier = layout.clips(root, "lift640", "matched")
    proof_keys = ["seed", "offset", "noise_sha", "digest", "full_sha", "latent_sha"]
    plan = pd.DataFrame(rows(root / job, "basis.jsonl"))
    cohort(plan, method=ARMS, key=grid.CASES)
    verify = (
        pd.DataFrame(rows(root / "lift640", "basis.jsonl"))
        .query("method=='matched'")
        .set_index("key")
    )
    metadata = []
    for arm in ARMS:
        records = layout.clips(root, job, arm)
        cohort(records.reset_index(), key=grid.CASES, shift=cosine.SHIFTS)
        fields = ["source", "residual", "input_hash"]
        if not (
            plan[plan.method.eq(arm)]
            .set_index("key")
            .sort_index()[fields]
            .equals(verify[fields].sort_index())
            and earlier[proof_keys[:3]].equals(records[proof_keys[:3]])
            and (earlier.full_sha.eq(records.full_sha) == (arm == "matched")).all()
            and (arm != "matched" or earlier[proof_keys].equals(records[proof_keys]))
        ):
            raise ValueError("Different matched noise, playback or state")
        counts = details["positions"]
        metadata.append(
            {
                "method": arm,
                "mixed": counts.get(arm + "/mixed", 0),
                "scaled1": counts.get(arm + "/scaled0", 0),
                "scaled2": counts.get(arm + "/scaled1", 0),
                "steps": counts[arm + "/steps"],
                "video": counts[arm + "/self"],
                "cross": counts[arm + "/cross"],
                "hits": details["schedules"][arm]["schedule_hits"],
            }
        )
    cases = pd.DataFrame(rows(root / job, "clips.jsonl", "clips"))
    audit_job = job + "-coverage"
    if (
        finished(root, audit_job)["source"] != job
        or finished(root, "iq-" + job)["weights"] != score_iqa.SHA
    ):
        raise ValueError("Coverage or quality scorer differs")
    people = pd.DataFrame(rows(root / audit_job, "all.jsonl", "clips"))
    idx = ["method", "key", "shift"]
    edits = cases[idx + ["digest", "seed"]].merge(
        people, on=idx + ["digest", "seed"], validate="1:1"
    )
    scores = pd.DataFrame(rows(root / ("iq-" + job), "technical.jsonl", "rows"))
    cohort(scores, method=ARMS, key=grid.CASES, shift=cosine.SHIFTS, width=[512, 640])
    if not (scores.panel.eq("clip").all() and scores.n.eq(8).all()):
        raise ValueError("Unexpected MUSIQ measurements")
    views = (
        scores.pivot(index=idx, columns="width", values="mean")
        .rename(columns={512: "at512", 640: "at640"})
        .reset_index()
    )
    data = edits.drop(columns="digest").merge(views, on=idx, validate="1:1")
    cohort(data, method=ARMS, key=grid.CASES, shift=cosine.SHIFTS)
    return (
        data.assign(job=job),
        pairing(root, job),
        pd.DataFrame(metadata).assign(job=job),
    )


def coverage(frames, times, counts, jobs=(JOB, BAND)):
    for table in (frames, times, counts):
        if not np.isfinite(table.select_dtypes("number")).all().all():
            raise ValueError("Missing score")
    cohort(frames, job=jobs, method=ARMS, key=grid.CASES, shift=cosine.SHIFTS)
    for table in (times, counts):
        cohort(table, job=jobs, method=ARMS)
    for d in counts.itertuples():
        a, b = SCALES[d.method]
        if not (
            d.steps == 368
            and d.cross == d.video
            and d.hits > 0
            and d.hits + d.video == d.steps
            and d.scaled1 == int(a != 1) * d.video // 2
            and d.scaled2 == int(b != 1) * d.video // 2
            and d.mixed == (d.scaled1 + d.scaled2) * int(d.job == BAND)
        ):
            raise ValueError("Unexpected position cache or rotation")
    if not (
        frames.groupby(KEYS)[["seed", "n"]].nunique().eq(1).all().all()
        and frames.n.gt(0).all()
        and frames["first"].isin([0, 1]).all()
        and frames.detected.between(frames["first"], frames.n).all()
        and frames.sampled.eq((frames.n + 4) // 5).all()
        and frames.available.between(frames["first"], frames.sampled).all()
        and frames.available.le(frames.detected).all()
        and (frames.detected - frames.available).le(frames.n - frames.sampled).all()
        and frames.outer.eq(0).eq(frames.method.eq("matched")).all()
        and frames[["outer", "initial"]].ge(0).all().all()
        and frames[["at512", "at640"]].gt(0).all().all()
        and times.blocks.eq(80).all()
        and (times.late > 0).eq(times.max_ms > 640).all()
    ):
        raise ValueError("Invalid detection, clip, size or timing")
    p = frames.assign(
        visible=frames.detected / frames.n,
        enough=frames.available >= 0.75 * frames.sampled,
    )
    report = p.groupby(["job", "method"]).agg(
        begins=("first", "sum"),
        coverage=("visible", "mean"),
        usable=("enough", "sum"),
        outer=("outer", "median"),
        at512=("at512", "median"),
        at640=("at640", "median"),
    )
    return report.join(times.set_index(["job", "method"])[["p50", "p95", "late"]])


def export(root):
    groups = list(zip(*(screen(root, k) for k in (JOB, BAND)), strict=True))
    cases, cost, counts = [pd.concat(g, ignore_index=True) for g in groups]
    coverage(cases, cost, counts)
    return {
        "rotation_cases": cases,
        "rotation_speed": cost,
        "rotation_check": counts,
        **band_results(root),
    }


def band_results(root):
    if finished(root, BAND + "-sc")["common_grid"] != [512, 384]:
        raise ValueError("Expected the common grid")
    control = {
        (r["key"], r["shift"]): r
        for r in rows(root / "confirm512-sc", "metrics.jsonl", "clips")
    }
    data = pd.concat(measured(root, BAND, 640, control, ARMS), ignore_index=True)
    return {
        "space_cases": data,
    }


def audit(data, cost, details, coupled, small):
    for t in (data, cost, details):
        if not np.isfinite(t.select_dtypes("number")).all().all():
            raise ValueError("Missing measurement")
    cohort(data, method=ARMS, key=grid.CASES, shift=cosine.SHIFTS, width=[640])
    cohort(cost, method=ARMS)
    cohort(details, method=ARMS)
    for d in details.itertuples():
        a, b = SCALES[d.method]
        if not (
            d.steps == 368
            and d.video == d.cross
            and d.video + d.hits == d.steps
            and d.hits > 0
            and bool(d.scaled1) == (a != 1)
            and bool(d.scaled2) == (b != 1)
        ):
            raise ValueError("Unmatched self/cross calls or scale")
    return geometry(data, cost, coupled, small)


def geometry(data, cost, coupled, small):
    ref = (
        small[(small.width == 512) & small["shift"].isin(cosine.SHIFTS)]
        .set_index(KEYS)
        .sort_index()
    )
    arms = {m: t.set_index(KEYS).sort_index() for m, t in data.groupby("method")}
    anchor = arms["matched"]
    archived = (
        coupled[(coupled.width == 640) & (coupled.method == "matched")]
        .set_index(KEYS)
        .sort_index()
    )
    cols = [
        "score512",
        "score640",
        "speech",
        *grid.MOTION,
        "head_rmse",
        "shoulder_rmse",
    ]
    if not (
        ref.index.equals(anchor.index)
        and archived.index.equals(anchor.index)
        and np.allclose(anchor[cols], archived[cols], atol=0.001)
        and data.groupby(KEYS)[["stress", "total", "seed", "offset", "quiet_n"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and data.used.le(data.total).all()
        and (data.used / data.total).min() >= 0.90
        and cost.blocks.eq(80).all()
        and cost.late.gt(0).eq(cost.max_ms.gt(640)).all()
    ):
        raise ValueError("Unmatched measurement cohorts")
    speed = cost.set_index("method")
    measures = []
    for method, part in arms.items():
        ok = True
        row = {"method": method}
        for k in ("head", "shoulder"):
            ratio = part[k] / ref[k]
            diff = (ratio - 1).abs()
            target = (anchor[k] / ref[k] - 1).abs()
            rms = (part[k + "_rmse"] / anchor[k + "_rmse"]).median()
            ok &= (
                0.9 <= ratio.median() <= 1.15
                and diff.median() < target.median()
                and rms <= 1.05
            )
            row[k] = ratio.median()
            row[k + "_err"] = diff.median()
            row[k + "_rms"] = rms
        for stress in (False, True):
            a = part[part.stress.eq(stress)]
            b = ref[ref.stress.eq(stress)]
            delta = a.speech.abs().mean() - b.speech.abs().mean()
            row["sync_" + str(int(stress))] = delta
            ok &= (
                delta <= 10
                and a.false_open.sum() <= b.false_open.sum()
                and a.missed_active.sum() <= b.missed_active.sum()
            )
        large = part.score640 - ref.score640
        change = (part.score512 - ref.score512).median()
        row.update(
            misses=part.missed_active.sum(),
            openings=part.false_open.sum(),
            small=change,
            large=large.median(),
            wins=large.gt(0).sum(),
        )
        row["passed"] = bool(
            ok
            and change >= -0.5
            and large.gt(0).sum() >= 12
            and large.median() >= 0.5
            and not speed.loc[method, "late"]
            and speed.loc[method, "p95"] <= 1.05 * speed.loc["matched", "p95"]
        )
        measures.append(row)
    return pd.DataFrame(measures)


BODY = "body640"


def body_results(root):
    from . import body

    job = BODY
    arms = tuple(body.ARMS)
    spec = json.loads((root / job / "protocol.json").read_text())
    result = finished(root, job, thermal=True)
    check = result["interventions"]
    if not (
        spec["body"]
        and spec["couple"]
        and spec["confirm"]
        and not spec["spatial"]
        and not spec["band"]
        and spec["width"] == 640
        and spec["height"] == 480
        and spec["seed_offset"] == 51889
        and tuple(spec["methods"]) == arms
        and not result["graphs"]["eager"]
        and not result["release"]
        and check["sites"] == 4 * len(body.LAYERS)
        and check["gain"] == body.AMOUNT
        and tuple(check["layers"]) == body.LAYERS
        and {k: tuple(v) for k, v in check["arms"].items()} == body.ARMS
        and check["stages"] == dict.fromkeys(arms, 17)
        and check["checked"] == result["clips"] == 16 * len(arms)
        and finished(root, job + "-sc")["common_grid"] == [512, 384]
        and finished(root, job + "-coverage")["clips"] == result["clips"]
    ):
        raise ValueError("Unmatched regional intervention")
    controls = {
        (r["key"], r["shift"]): r
        for r in rows(root / "confirm512-sc", "metrics.jsonl", "clips")
    }
    earlier = layout.clips(root, "lift640", "matched")
    data = pd.concat(measured(root, job, 640, controls, arms), ignore_index=True)
    coverage = pd.DataFrame(rows(root / (job + "-coverage"), "all.jsonl"))
    plan = pd.DataFrame(rows(root / job, "basis.jsonl"))
    cohort(plan, key=grid.CASES, method=arms)
    fields = ["source", "residual", "input_hash"]
    base = (
        pd.DataFrame(rows(root / "lift640", "basis.jsonl"))
        .query("method=='matched'")
        .set_index("key")
        .sort_index()[fields]
    )
    for k in arms:
        info = layout.clips(root, job, k)
        fixed = ["seed", "offset", "noise_sha"]
        if k == "matched":
            fixed += ["digest", "full_sha", "latent_sha"]
        if not (
            plan[plan.method.eq(k)].set_index("key").sort_index()[fields].equals(base)
            and info[fixed].equals(earlier[fixed])
        ):
            raise ValueError("Different input or unchanged control")
        indexed = coverage[coverage.method.eq(k)].set_index(KEYS).sort_index()
        if not info.digest.equals(indexed.digest):
            raise ValueError("Coverage scorer used another clip")
    public = coverage[
        ["key", "shift", "method", "seed", "first", "detected", "n", "outer"]
    ]
    data = data.merge(public, on=["key", "shift", "method", "seed"], validate="1:1")
    return {"regional640": data, "regional640_speed": pairing(root, job)}


def body_check(data, cost, coupled, small):
    from . import body

    for t in (data, cost):
        if not np.isfinite(t.select_dtypes("number")).all().all():
            raise ValueError("Invalid regional measurement")
    cohort(data, method=body.ARMS, key=grid.CASES, shift=cosine.SHIFTS, width=[640])
    cohort(cost, method=body.ARMS, job=[BODY])
    if not (
        data.detected.between(data["first"], data.n).all()
        and data.n.gt(0).all()
        and data["first"].isin([0, 1]).all()
        and data.outer.eq(0).eq(data.method.eq("matched")).all()
    ):
        raise ValueError("Invalid outer response or coverage")
    result = geometry(data, cost, coupled, small).set_index("method")
    result["detected"] = (
        data.groupby("method").detected.sum() / data.groupby("method").n.sum()
    )
    result["outer"] = data.groupby("method").outer.median()
    base = result.loc["matched"]
    result["preserves"] = (
        result.misses.le(base.misses)
        & result.openings.le(base.openings)
        & result.detected.ge(base.detected)
    )
    result["specific"] = False
    for source in ("audio", "self"):
        result.loc[source + "Body", "specific"] = (
            result.loc[source + "Body", "shoulder_err"]
            < result.loc[source + "Top", "shoulder_err"]
        )
    result["retain"] = result.passed & result.preserves & result.specific
    return result
