"""Frozen transfer checks. The audio clock belongs to the recording, not the face."""

import json

import numpy as np
import pandas as pd

from phase1 import TH, movement, timing
from phase2.analyze import rows
from phase3 import panels, report, score_iqa, score_phonetic
from phase3.media_clock import correct
from phase3.records.common import KEY, cohort, finished

from . import episodes
from .generalization import ARMS, DEVELOPMENT, PORTRAITS, SEED, roster


def measurements(row, *, count_active=False):
    # Keep the source ID used by the clock audit. Retain the rendered
    # portrait separately. Changing the face does not change the PCM.
    source = dict(row, key=row["key"][:-6] + "call07")
    fixed = correct(source)
    ticks = np.arange(len(row["gaps"]))
    shown = ticks[(89 + row["offset"] + ticks) % 25 != 24]
    info = timing(fixed, shown)
    motion = movement(row)
    result = {k: row[k] for k in KEY}
    result.update(
        {
            key: info[key]
            for key in (
                "missed_active",
                "miss",
                "missing",
                "quiet_n",
                "false_open",
                "no_closure",
                "edge",
                "signed",
                "absolute",
                "excursion",
                "word_mae",
            )
        }
    )
    for k in ("head", "shoulder", "background"):
        tracks = motion[k].dropna()
        result[k] = tracks.median() if len(tracks) else np.nan
        result[k + "_lost"] = len(motion) - len(tracks)
    result["flow_steps"] = len(motion)
    g = np.asarray(fixed["gaps"], dtype=float)
    ref = np.asarray(fixed["reference"], dtype=float)
    start = round(fixed["pause"][1] * 25)
    post = shown[(shown >= start) & (shown < start + 10)]
    target = post[ref[post] > TH]
    if count_active:
        pause = round(fixed["pause"][0] * 25)
        outside = shown[(shown < pause) | (shown >= start)]
        indicated = outside[ref[outside] > TH]
        result.update(
            reference_n=len(indicated), active_miss=int((g[indicated] <= TH).sum())
        )
    prior = episodes.ending_ticks(fixed, ref)
    active = prior[ref[prior] > TH]
    result.update(first_n=len(target))
    for hit in episodes.study(source):
        cutoff = hit["threshold"]
        suffix = str(round(cutoff * 1000))
        result["first" + suffix] = int((g[target] <= cutoff).sum())
        result["last" + suffix] = int((g[active] <= cutoff).sum())
        result["duration" + str(round(cutoff * 1000))] = hit["long_ms"]
        if cutoff == TH:
            if (
                hit["false_open"] != info["false_open"]
                or hit["quiet_n"] != info["quiet_n"]
            ):
                raise ValueError("Two quiet masks disagree")
            result.update(
                {
                    k: hit[k]
                    for k in (
                        "sustained",
                        "excess",
                        "above_ms",
                        "available",
                        "late_word",
                        "suppressed",
                        "active_n",
                    )
                }
            )
    return result


def worksheet(root, job):
    from .crossed import DESIGNS as SCHEDULE

    ref, steps, arms = SCHEDULE.get(job, (job, 2, ARMS))
    native = arms == ("adaptive",)
    stride = 1 if native else 2
    source = root / job
    design = json.loads((source / "protocol.json").read_text())
    done = finished(root, job, thermal=True)
    offset, seed = SEED[ref]
    plan = {r["key"]: r for r in roster(json.loads(panels.CASES.read_text()))}
    if not (
        design["width"] == 512
        and design["height"] == 384
        and design["cue_cache"]
        and not design["swap_cues"]
        and not design["freeze_text"]
        and design["cases"] == list(range(len(plan)))
        and design["shifts"] == [offset]
        and design["seed_offset"] == seed
        and tuple(design["methods"]) == arms
        and design.get("native_steps", 2) == steps
        and done["clips"] == len(arms) * len(plan)
        and not done["release"]
    ):
        raise ValueError("Portrait test no longer has the frozen settings")
    observations = rows(source, "observations.jsonl")
    cohort(pd.DataFrame(observations), key=plan)
    regions = json.loads((root / "regions" / "regions.json").read_text())
    for obs in observations:
        r = plan[obs["key"]]
        if (
            obs["pcm"] != r["pcm_sha"]
            or obs["reference"] != r["video_sha"]
            or obs["image"] != regions[r["who"]]["sha"]
        ):
            raise ValueError("Wrong source record")
    ph = finished(root, "ph-" + job)
    iq = finished(root, "iq-" + job)
    if not (
        ph["source"] == job
        and ph["model"] == score_phonetic.MODEL
        and ph["weights"] == score_phonetic.WEIGHT
        and iq["jobs"] == [job]
        and iq["weights"] == score_iqa.SHA
    ):
        raise ValueError("Wrong quality model or score source")
    versions = [
        json.loads((root / f / "conditions.json").read_text())
        for f in (job, "tailgain")
    ]
    if any(
        versions[0][k] != versions[1][k]
        for k in ("base_sha", "adapter_sha", "portrait_sha")
    ):
        raise ValueError("Changed checkpoint or source")
    clips = rows(source, "clips.jsonl", "clips")
    measures = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
    speech = rows(root / ("ph-" + job), "speech.jsonl", "rows")
    technical = pd.DataFrame(rows(root / ("iq-" + job), "technical.jsonl", "rows"))
    cohort(technical, key=plan, shift=[offset], method=arms, width=[512, 640])
    if not (
        technical.n.eq(8).all()
        and technical.job.eq(job).all()
        and technical.panel.eq("clip").all()
    ):
        raise ValueError("Incomplete image comparison")
    image = technical.pivot(index=KEY, columns="width", values="mean").rename(
        columns={512: "technical", 640: "larger"}
    )
    packets = pd.DataFrame(rows(source, "packets.jsonl"))
    histories = packets.groupby(KEY).ms.apply(list)
    trials = []
    times = []
    rng = {}
    latent = {}
    for c, d, s in zip(clips, measures, speech, strict=True):
        key = c["key"]
        r = plan[key]
        ix = tuple(c[q] for q in KEY)
        if not (
            all(d[k] == v for k, v in c.items())
            and all(c[k] == s[k] for k in (*KEY, "digest"))
            and c["offset"] == r["offset"] + offset
            and c["shift"] == offset
            and c["portrait"] == r["who"]
            and c["seed"] == r["seed"] + seed
            and c["stress"] == bool(r["warnings"])
            and c["cut"] == r["cut"]
            and c["pause"] == r["pause"]
            and c["first_ticks"] == (39 if native else 23)
            and histories[ix] == c["ms"]
            and len(c["ms"]) == stride * 5
        ):
            raise ValueError("Broken recording or clip pairing")
        if c["noise_sha"] != rng.setdefault(key, c["noise_sha"]):
            raise ValueError("Acoustic conditions consumed different noise")
        if (
            c["method"] in ("tailRamp", "upperRamp")
            and latent.setdefault(key, c["latent_sha"]) != c["latent_sha"]
        ):
            raise ValueError("Output correction changed recurrent state")
        trial = measurements(d, count_active=job in SCHEDULE)
        trial.update({q: s[q] for q in ("windows", "separation", "lag_ms", "distance")})
        trial.update(image.loc[ix].to_dict())
        trials.append(dict(trial, job=job, seed=c["seed"], display_exact=1))
        for i in range(0, len(c["ms"]), stride):
            times.append(
                {
                    "job": job,
                    "key": key,
                    "shift": offset,
                    "method": c["method"],
                    "block": i // stride,
                    "front": c["ms"][i],
                    "back": 0.0 if native else c["ms"][i + 1],
                }
            )
    report.timings(
        pd.DataFrame(clips).assign(peak_gib=lambda t: t.peak / 2**30), packets
    )
    return pd.DataFrame(trials), pd.DataFrame(times)


def export(root):
    measurements, work = zip(*(worksheet(root, j) for j in SEED), strict=True)
    return {
        "portrait_turns": pd.concat(measurements, ignore_index=True),
        "portrait_service": pd.concat(work, ignore_index=True),
        "portrait_body": pd.concat([body(root, j) for j in SEED], ignore_index=True),
    }


def summary(df, cost, group="transfer"):
    keys = [f"case-{i}-{p}" for i in range(1, 5) for p in PORTRAITS]
    for job, (offset, seed) in SEED.items():
        g = df[df.job == job]
        cohort(g, key=keys, shift=[offset], method=ARMS)
        cohort(
            cost[cost.job == job], key=keys, shift=[offset], method=ARMS, block=range(5)
        )
        exp = seed + 100 * g.key.str[5].astype(int) + g.key.str[-2:].astype(int)
        if not (
            g.seed.eq(exp).all()
            and g.groupby("key")[["quiet_n", "available", "active_n", "windows"]]
            .nunique()
            .eq(1)
            .all()
            .all()
        ):
            raise ValueError("Changed transfer pairing")
    if not (
        set(df.job) == set(cost.job) == set(SEED)
        and df.display_exact.eq(1).all()
        and df.shoulder.isna().eq(df.shoulder_lost.eq(df.flow_steps)).all()
        and df.shoulder_lost.between(0, df.flow_steps).all()
        and df.shoulder.dropna().gt(0).all()
        and np.isfinite(
            df.drop(columns=["signed", "absolute", "shoulder"]).select_dtypes("number")
        )
        .all()
        .all()
        and df.signed.isna().eq(df.miss.gt(0)).all()
        and df.absolute.eq(df.signed.abs()).where(df.miss.eq(0), True).all()
        and cost[["front", "back"]].gt(0).all().all()
        and np.isfinite(cost[["front", "back"]]).all().all()
        and df["duration80"].between(160 * df.sustained, df.above_ms).all()
        and df.above_ms.between(40 * df.false_open, 80 * df.false_open).all()
        and df.filter(regex="^duration").diff(axis=1).fillna(0).le(0).all().all()
        and df.suppressed.between(0, df.active_n).all()
        and df.false_open.between(0, df.quiet_n).all()
        and df.first80.eq(df.missed_active).all()
        and df.last80.eq(df.suppressed).all()
        and df.first110.le(df.first_n).all()
        and df.last110.le(df.active_n).all()
        and all(
            df.filter(regex="^" + name + "[0-9]+$")
            .diff(axis=1)
            .fillna(0)
            .ge(0)
            .all()
            .all()
            for name in ("first", "last")
        )
    ):
        raise ValueError("Unreliable release or duration score")
    if group not in ("transfer", "development", "all"):
        raise ValueError("Unknown group")
    keep = [
        k
        for k in keys
        if group == "all" or (k[-6:] in DEVELOPMENT) == (group == "development")
    ]
    result = []
    for job in SEED:
        t = df[df.key.isin(keep) & df.job.eq(job)]
        u = cost[cost.key.isin(keep) & cost.job.eq(job)]
        by = {k: d.set_index("key") for k, d in t.groupby("method")}
        for k in ARMS:
            a, b = by[k], by["joint"]
            y = u[u.method == k]
            result.append(
                {
                    "job": job,
                    "method": k,
                    "n": len(a),
                    "quiet": a.quiet_n.sum(),
                    "false": a.false_open.sum(),
                    "long_ms": a.duration80.sum(),
                    "short_ms": a.above_ms.sum() - a.duration80.sum(),
                    "late": a.suppressed.sum(),
                    "missed": a.missed_active.sum(),
                    "missing": a.missing.sum(),
                    "unmeasured": a.shoulder.isna().sum(),
                    "coverage": (a.shoulder.notna() & b.shoulder.notna()).sum(),
                    "flow_lost": a.shoulder_lost.sum()
                    + a.head_lost.sum()
                    + a.background_lost.sum(),
                    "steps": a.flow_steps.sum(),
                    "miss": a.miss.sum(),
                    "edge": a.edge.sum(),
                    "signed": a.signed.median(),
                    "absolute": a.absolute.median(),
                    "excursion": (a.excursion / b.excursion).median(),
                    "head": (a["head"] / b["head"]).median(),
                    "shoulder": (a.shoulder / b.shoulder).median(),
                    "margin": a.separation.median(),
                    "tech": a.technical.median(),
                    "larger": a.larger.median(),
                    "p95": (y.front + y.back).quantile(0.95),
                    "over": (y[["front", "back"]] > 640).sum().sum(),
                }
            )
    return pd.DataFrame(result).set_index(["job", "method"])


def decision(stats):
    lines = []
    for j in SEED:
        x = stats.loc[j]
        baseline = x.loc["joint"]
        for k in ("tailRamp", "upperRamp"):
            row = x.loc[k]
            lines.append(
                {
                    "job": j,
                    "method": k,
                    "closure": row.long_ms <= baseline.long_ms / 2
                    and row.long_ms < x.loc["aboveRamp", "long_ms"],
                    "late": row.late <= baseline.late,
                    "active": row.missed <= baseline.missed,
                    "tracking": x[["missing", "flow_lost"]].eq(0).all().all(),
                    "motion": 0.90 <= row["head"] <= 1.15
                    and 0.90 <= row.shoulder <= 1.15,
                    "onset": row.miss <= baseline.miss
                    and row.absolute <= baseline.absolute + 40
                    and row.signed <= baseline.signed + 40,
                    "av": row.margin >= baseline.margin - 0.1,
                    "quality": row.tech >= baseline.tech - 0.5
                    and row.larger >= baseline.larger - 0.5,
                    "service": row.over == 0 and row.p95 <= 1.05 * baseline.p95,
                }
            )
    return pd.DataFrame(lines).set_index(["job", "method"])


def body_steps(root, job):
    from .torso import GAMMA, GRID

    path = root / (job + "-torso")
    spec = finished(root, job + "-torso")
    if not (
        spec["gamma"] == GAMMA
        and spec["source"] == job
        and spec["grid"] == GRID
        and np.allclose(spec["synthetic"], [2, 1], atol=0.05, rtol=0)
    ):
        raise ValueError("Uncalibrated body reading")
    out = []
    for sample, raw in zip(
        rows(path, "shoulder.jsonl", "rows"),
        rows(root / (job + "-sc"), "metrics.jsonl", "clips"),
        strict=True,
    ):
        older = movement(raw)
        if any(sample[k] != raw[k] for k in (*KEY, "digest")) or list(older.index) != [
            s[0] for s in sample["steps"]
        ]:
            raise ValueError("Different shoulder frames")
        for i, zone, bright, good, velocity in sample["steps"]:
            if not (
                len(zone) == len(bright) == len(good) == 3
                and all(
                    x >= y >= z >= 0 for x, y, z in zip(zone, bright, good, strict=True)
                )
                and (min(good) < 6) == (velocity is None)
            ):
                raise ValueError("Broken feature counts")
            out.append(
                {
                    "job": job,
                    **{k: sample[k] for k in KEY},
                    "tick": i,
                    "empty": int(min(zone) < 6),
                    "texture": int(min(zone) >= 6 and min(bright) < 6),
                    "unstable": int(min(bright) >= 6 and min(good) < 6),
                    "new": velocity,
                    "old": older.at[i, "shoulder"],
                }
            )
    return pd.DataFrame(out)


def body(root, job):
    x = body_steps(root, job)
    fields = ["job", "key", "shift", "tick"]
    if (
        x.duplicated([*fields, "method"]).any()
        or not x.groupby(fields).size().eq(len(ARMS)).all()
    ):
        raise ValueError("Unpaired body readout")
    # Use the same step in all four arms, separately for each measurement.
    for col in ("old", "new"):
        x[col + "_all"] = x[col].where(
            x.groupby(fields)[col].transform("count") == len(ARMS)
        )
    keys = ["job", *KEY]
    z = x.groupby(keys)
    base = z[["empty", "texture", "unstable"]].sum()
    for col in ("old", "new", "old_all", "new_all"):
        base[col] = z[col].median()
        base[col + "_n"] = z[col].count()
    return base.reset_index()


def body_report(d, m):
    x = m.merge(
        d[["job", *KEY, "flow_steps", "shoulder_lost", "shoulder"]],
        on=["job", *KEY],
        how="outer",
        validate="1:1",
    )
    if not (
        x.flow_steps.eq(x.new_n + x["empty"] + x.texture + x.unstable).all()
        and x.flow_steps.eq(x.old_n + x.shoulder_lost).all()
        and np.allclose(x.old, x.shoulder, equal_nan=True)
        and all(
            (
                x[a + "_n"].ge(0)
                & x[a + "_n"].le(x.flow_steps)
                & x[a].isna().eq(x[a + "_n"].eq(0))
            ).all()
            for a in ("old", "new", "old_all", "new_all")
        )
        and x.groupby(["job", "key"])[["old_all_n", "new_all_n"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and x.old_all_n.le(x.old_n).all()
        and x.new_all_n.le(x.new_n).all()
        and x[["empty", "texture", "unstable"]].ge(0).all().all()
    ):
        raise ValueError("Shoulder totals disagree")
    x["id"] = x.key.str[-6:]
    out = []
    for j in SEED:
        u = x[(x.job == j) & ~x.id.isin(DEVELOPMENT)]
        ref = u[u.method == "joint"].set_index("key")
        for name in ARMS:
            v = u[u.method == name].set_index("key")
            comparable = v[["old", "new"]].dropna().rank()
            # Keep zero coverage explicit, even when the median ignores NA.
            out.append(
                {
                    "job": j,
                    "method": name,
                    "steps": int(v.flow_steps.sum()),
                    "empty": int(v["empty"].sum()),
                    "texture": int(v.texture.sum()),
                    "flow": int(v.unstable.sum()),
                    "old": int(v.old_n.sum()),
                    "new": int(v.new_n.sum()),
                    "pairs": int(v.new_all_n.sum()),
                    "clips": int(v.new_all.notna().sum()),
                    "old_ratio": (v.old_all / ref.old_all).median(),
                    "new_ratio": (v.new_all / ref.new_all).median(),
                    "rank": comparable.new.corr(comparable.old)
                    if len(comparable) > 1
                    else np.nan,
                }
            )
    return pd.DataFrame(out).set_index(["job", "method"])


def transfer(df, method="tailRamp"):
    x = df.assign(id=df.key.str[-6:])
    x = x[~x.id.isin(DEVELOPMENT)]
    fields = ["duration80", "missed_active", "suppressed"]
    by_id = (
        x[x.method.isin(("joint", method))]
        .groupby(["id", "method"])[fields]
        .sum()
        .unstack()
    )
    vals = []
    for j in SEED:
        v = x[x.job == j]
        for threshold in episodes.CUTS:
            cols = [
                k + str(round(threshold * 1000)) for k in ("duration", "first", "last")
            ]
            t = v.groupby("method")[cols].sum()
            base = t.loc["joint"]
            for k in (method, "aboveRamp"):
                y = t.loc[k]
                vals.append(
                    {
                        "job": j,
                        "threshold": threshold,
                        "method": k,
                        "control": base.iloc[0],
                        "treated": y.iloc[0],
                        "first_delta": y.iloc[1] - base.iloc[1],
                        "last_delta": y.iloc[2] - base.iloc[2],
                    }
                )
    return by_id, pd.DataFrame(vals)
