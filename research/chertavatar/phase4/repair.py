"""Evaluate a cancellable suffix. Pair the same audio position and packet phase."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from . import suffix_anchor
from .natural import CASES
from .tangent import CONFIRM, CONFIRM_JOBS, HELD, LATE_JOBS, TRAJECTORY

ID = ["key", "index", "phase"]
SCANS = ["raw", "wire"]
ORDER = ["original", "repair", "oracle"]
JUMPS = [f"{m}{t}" for t in (8, 16) for m in ("head", "torso", "change", "flash")]


def export(root):
    control = rows(root / "cutclean", "trials.jsonl", "rows")
    altered = rows(root / "cutjump", "trials.jsonl", "rows")
    for job in ("cutclean", "cutjump"):
        finished(root, job, thermal=True)

    def tag(r):
        return tuple(r[k] for k in ID)

    ref = {tag(r): r for r in control}
    if len(ref) != len(control) or len(control) != len(altered):
        raise ValueError("Unmatched controls")
    entries = []
    for r in altered:
        p = ref[tag(r)]
        if not all(p[k] == r[k] for k in ("source", "old", "noise", "tick")):
            raise ValueError("Additional checkpoints changed the output")
        a, b, c = r["methods"]
        if [x["method"] for x in (a, b, c)] != ORDER or any(
            a[k] != b[k] for k in ("head", "prefix")
        ):
            raise ValueError("Changed committed frames")
        entries.append(
            {
                **{
                    k: r[k]
                    for k in (
                        *ID,
                        "tick",
                        "service",
                        "repair",
                        "resume",
                        "codec",
                        "stored",
                        "extra",
                        "peak",
                        "total_peak",
                        "restored",
                    )
                },
                "base": p["service"],
                "matched": True,
                "prior_changed": a["head"] != c["head"],
            }
        )
    obs = pd.DataFrame(rows(root / "cutjump-sc", "observations.jsonl", "rows"))
    return {"cut_times": pd.DataFrame(entries), "cut_result": obs}


def fits(speed, previous, margin):
    """Upper bound assuming an idle GPU at cancellation and an editable receiver."""
    if margin < 0 or not np.isfinite(margin):
        raise ValueError("Invalid reserve")
    costs = speed.repair + speed.codec
    p95 = costs.quantile(0.95)
    reserve = previous.old_motion - 320.0 - margin
    return pd.DataFrame(
        {
            "phase": previous.phase,
            "cut": previous.cut,
            "stale": previous.old_motion,
            "available": reserve,
            "fit": reserve >= p95,
            "exposure": previous.old_motion - 320.0 * (reserve >= p95),
            "reserve": margin,
            "p95": p95,
        }
    )


def validate(speed, observed):
    groups = {"key": CASES, "index": [0, 1], "phase": [0, 16]}
    cohort(speed, **groups)
    cohort(observed, **groups, method=ORDER, panel=SCANS)
    data = observed.merge(
        speed[ID + ["tick"]], on=ID, validate="m:1", suffixes=("", "_ref")
    )
    if not (
        speed.groupby(["key", "index"]).tick.nunique().eq(1).all()
        and data.tick.eq(data.tick_ref).all()
        and speed.restored.all()
        and speed.matched.all()
        and speed[["service", "repair", "codec", "base", "resume", "stored", "extra"]]
        .gt(0)
        .all()
        .all()
        and speed.extra.lt(speed.stored).all()
        and data[[*JUMPS, "prior", "after", "returning", "max_open"]].ge(0).all().all()
        and data.split.gt(0).all()
        and data.loc[data.method != "repair", "split"]
        .eq(data.loc[data.method != "repair", "whole"])
        .all()
        and data.loc[data.method != "oracle"]
        .groupby([*ID, "panel"])
        .prior.nunique()
        .eq(1)
        .all()
        and np.isfinite(data.select_dtypes("number")).all().all()
        and np.isfinite(speed.select_dtypes("number")).all().all()
    ):
        raise ValueError("Invalid cut observation")
    return data


def continuity(frames, base):
    budget = pd.Series(
        {k: 0.05 if k.startswith(("change", "flash")) else 0.0 for k in JUMPS}
    )
    return (
        frames[JUMPS].quantile([0.5, 0.95])
        - 1.1 * base[JUMPS].quantile([0.5, 0.95])
        - budget
    ) > 0


def compare(speed, observed):
    data = validate(speed, observed)
    report = []
    for panel in SCANS:
        table = data[data.panel == panel].set_index(ID).sort_index()
        base = table[table.method == "original"]
        for method in ORDER:
            d = table[table.method == method]
            delta = (d.after - base.after).round(8)
            result = continuity(d, base)
            report.append(
                {
                    "panel": panel,
                    "method": method,
                    "after": d.after.median(),
                    "paired": delta.median(),
                    "better": delta.lt(0).sum(),
                    "later": d.returning.median(),
                    "cost_pct": 100 * (d.split.sum() / base.split.sum() - 1),
                    "failed50": int(result.loc[0.5].gt(0).sum()),
                    "failed95": int(result.loc[0.95].gt(0).sum()),
                    "p95_ratio": speed.service.quantile(0.95)
                    / speed.base.quantile(0.95),
                    "late": speed.service.gt(640).sum(),
                    "time": (speed.repair + speed.codec).quantile(0.95),
                }
            )
    return pd.DataFrame(report)


def codecs(root):
    raw = rows(root / "cutcodec", "recoded.jsonl", "rows")
    score = rows(root / "cutcodec-sc", "observations.jsonl", "rows")
    for a, b in zip(raw, score, strict=True):
        if any(a[k] != b[k] for k in a if k != "wire"):
            raise ValueError("Wrong frame set in controlled encoding")
    return pd.DataFrame(score)


def compare_codecs(replay, observed):
    """Change motion alone, coding alone or both at exactly the same cut."""
    cohort(
        replay,
        key=CASES,
        index=[0, 1],
        phase=[0, 16],
        method=["original", "repair"],
        variant=["reset", "keep"],
    )
    base = (
        observed[observed.panel.eq("wire") & ~observed.method.eq("oracle")]
        .set_index([*ID, "method"])
        .sort_index()
    )
    recorded = (
        replay[replay.method.eq("original").eq(replay.variant.eq("keep"))]
        .set_index([*ID, "method"])
        .sort_index()
    )
    cols = [*JUMPS, "prior", "after", "returning", "max_open", "tick"]
    if not (
        base.index.equals(recorded.index)
        and np.allclose(base[cols], recorded[cols], rtol=1e-5, atol=1e-7)
        and np.array_equal(base.split, recorded["size"])
        and replay.verified.all()
        and replay[["size", "replay_ms"]].gt(0).all().all()
        and np.isfinite(replay.select_dtypes("number")).all().all()
        and replay.groupby(ID).prior.nunique().eq(1).all()
        and replay.groupby([*ID, "method"]).returning.nunique().eq(1).all()
        and replay.groupby([*ID, "method"]).replay_ms.nunique().eq(1).all()
    ):
        raise ValueError("Unmatched repair or changed samples outside the splice")
    x = replay.set_index(ID).sort_index()
    first = x[x.method.eq("original") & x.variant.eq("keep")]
    result = []
    for (m, kind), arm in x.groupby(["method", "variant"]):
        fail = continuity(arm, first)
        result.append(
            {
                "method": m,
                "variant": kind,
                "change": arm.change8.median(),
                "flash95": arm.flash8.quantile(0.95),
                "head95": arm.head8.quantile(0.95),
                "after": (arm.after - first.after).median(),
                "cost_pct": 100 * (arm["size"].sum() / first["size"].sum() - 1),
                "failed50": int(fail.loc[0.5].sum()),
                "failed95": int(fail.loc[0.95].sum()),
            }
        )
    return pd.DataFrame(result)


DERIVATIVE = ("original", "repair", "sameAudio", "sameCue", "slope", "halfSlope")


SPATIAL = (
    "original",
    "repair",
    "halfSlope",
    "quarterSlope",
    "aboveSlope",
    "smallSlope",
    "lipFree",
)


STUDIES = {
    "cutmotion": DERIVATIVE,
    "cutlocal": SPATIAL,
    "cutpath": TRAJECTORY,
    "cutlate": TRAJECTORY,
    **dict.fromkeys(CONFIRM_JOBS, CONFIRM),
    **dict.fromkeys(suffix_anchor.JOBS, suffix_anchor.ARMS),
    **dict.fromkeys(suffix_anchor.MIXED, suffix_anchor.COMBINED),
}
LATE = [f"case-{1 + i // 2}-{who}" for i, who in enumerate(HELD)]


def motion(root, job="cutmotion"):
    arms = STUDIES[job]
    if job in CONFIRM_JOBS:
        prior_job = "cutlate" if job in LATE_JOBS else "cutpath"
        old = json.loads((root / prior_job / "protocol.json").read_text())
        new = json.loads((root / job / "protocol.json").read_text())
        if (
            not new["confirm_motion"]
            or new["spans"] != old["spans"]
            or new["trajectory"] != old["trajectory"]
            or new["cases"] != [[k, i + 82331] for k, i in old["cases"]]
        ):
            raise ValueError("Unmatched cut geometry or repeated noise")
    z = finished(root, job, thermal=True)
    if z["rows"] != 32 or not z["alternate"] or not z["counts"]:
        raise ValueError("Invalid derivative replay")
    source = {
        (s["key"], s["index"], s["phase"]): s
        for s in rows(root / "cutjump", "trials.jsonl", "rows")
    }
    anchored = job in suffix_anchor.JOBS
    comparison = {}
    if anchored:
        other = "cutlate" if job in LATE_JOBS else "cutpath"
        comparison = {
            tuple(r[k] for k in ID): r
            for r in rows(root / other, "trials.jsonl", "rows")
        }
    restored = {}
    if job in suffix_anchor.MIXED:
        saved = "cutsteady" if job in LATE_JOBS else "cutcode"
        for q in rows(root / saved, "trials.jsonl", "rows"):
            restored[tuple(q[k] for k in ID)] = next(
                m for m in q["methods"] if m["method"] == "bothCode"
            )
    samples = []
    for row in rows(root / job, "trials.jsonl", "rows"):
        methods = row["methods"]
        if (
            tuple(m["method"] for m in methods) != arms
            or not row["matched"]
            or len({m["prefix"] for m in methods}) != 1
        ):
            raise ValueError("Unverified replay")
        if anchored:
            ident = tuple(row[k] for k in ID)
            other = comparison[ident]
            if job in suffix_anchor.MIXED:
                anchor = next(m for m in methods if m["method"] == "bothCode")
                if any(
                    anchor[k] != restored[ident][k] for k in ("raw", "wire", "prefix")
                ):
                    raise ValueError("Anchor repeat changed")
            if (
                not 0 < row["code_bytes"] <= 2 * 192 * 128 * 4
                or row["code_bytes"] + other["context"] != row["context"]
                or any(
                    (m["method"], m["raw"], m["wire"])
                    != (a["method"], a["raw"], a["wire"])
                    for m, a in zip(methods[:3], other["methods"][:3], strict=True)
                )
            ):
                raise ValueError(
                    "Code anchors changed a control or failed storage check"
                )
        elif job not in (*CONFIRM_JOBS, "cutlate"):
            pairs = source[tuple(row[k] for k in ID)]["methods"]
            if (
                any(
                    m["raw"] != x["raw"]
                    for m, x in zip(methods[:2], pairs[:2], strict=True)
                )
                or methods[0]["prefix"] != pairs[0]["prefix"]
            ):
                raise ValueError("Different speech control")
        samples.extend(
            [
                {
                    **{k: row[k] for k in (*ID, "tick", "peak", "service", "context")},
                    "mode": row["profile"],
                    **(
                        {"rank": m["rank"]}
                        if arms
                        in (
                            TRAJECTORY,
                            CONFIRM,
                            suffix_anchor.ARMS,
                            suffix_anchor.COMBINED,
                        )
                        else {}
                    ),
                    **({"code_bytes": row["code_bytes"]} if anchored else {}),
                    **(
                        {"resume": m.get("resume", 0)}
                        if job in suffix_anchor.MIXED
                        else {}
                    ),
                    **(
                        {
                            "resume": m.get("resume", 0),
                            "ok8": m.get("ok8", False),
                            "ok16": m.get("ok16", False),
                            "shift8": m.get("shift8", 0),
                            "shift16": m.get("shift16", 0),
                        }
                        if job in CONFIRM_JOBS
                        else {}
                    ),
                    "method": m["method"],
                    "elapsed": m["elapsed"],
                }
                for m in row["methods"]
            ]
        )
    obs = pd.DataFrame(rows(root / (job + "-sc"), "observations.jsonl", "rows"))
    return obs.merge(
        pd.DataFrame(samples), on=[*ID, "method", "tick"], how="outer", validate="m:1"
    )


def paired_shoulders(table):
    """Both time points and every arm need a tracked shoulder in this pair."""
    fields = ["torso8", "torso16"]
    x = table[fields]
    if not (x.eq(-1) | (x.ge(0) & np.isfinite(x))).all().all():
        raise ValueError("Invalid shoulder value")
    usable = x.groupby(level=ID).min().ge(0).all(axis=1)
    if not usable.any():
        raise ValueError("No common shoulder coverage")
    cleaned = table.copy()
    cleaned.loc[~usable.reindex(table.index).values, fields] = np.nan
    return cleaned, int(usable.sum())


def compare_motion(
    d, observed=None, codec=None, *, repeat=None, job="cutmotion", readouts=None
):
    arms = STUDIES[job]
    confirm = job in CONFIRM_JOBS
    anchored = job in suffix_anchor.JOBS
    path = anchored or arms in (TRAJECTORY, CONFIRM)
    spatial = path or job == "cutlocal"
    late = job in LATE_JOBS
    extra_arms = ("lipPath", "weakPath") if path else ("lipFree", "smallSlope")
    eligible = extra_arms if spatial else ("slope", "halfSlope")
    mixed = job in suffix_anchor.MIXED
    if mixed and not (
        d.resume.gt(0).eq(d.method.ne("original")).all()
        and d.groupby([*ID, "method"]).resume.nunique().eq(1).all()
        and all((d[f"support{t}"].ge(6) == d[f"dense{t}"].ge(0)).all() for t in (8, 16))
    ):
        raise ValueError("Missing resumption clock or invalid dense support")
    if anchored:
        eligible = ("easeBoth",) if mixed else ("bothCode",)
        if not (
            d.code_bytes.between(1, 2 * 192 * 128 * 4).all()
            and d.code_bytes.nunique() == 1
        ):
            raise ValueError("Inconsistent speculative video code size")
    cohort(
        d,
        key=LATE if late else CASES,
        index=[0, 1],
        phase=[0, 16],
        panel=SCANS,
        method=arms,
    )
    if confirm:
        eligible = CONFIRM[-2:]
        positions = d.method.isin(eligible)
        if not (
            d.resume.gt(0).eq(d.method.ne("original")).all()
            and d.groupby([*ID, "method"])[
                ["resume", "shift8", "shift16", "ok8", "ok16", "elapsed"]
            ]
            .nunique()
            .eq(1)
            .all()
            .all()
            and all(
                d[f"shift{tick}"].between(0, 2.500001).all()
                and (~d[f"ok{tick}"] | positions).all()
                and (d[f"ok{tick}"] | d[f"shift{tick}"].eq(0)).all()
                for tick in (8, 16)
            )
        ):
            raise ValueError("Unmatched continuation")
    if path:
        cohort(
            d,
            key=LATE if late else CASES,
            index=[0, 1],
            phase=[0, 16],
            panel=SCANS,
            rank=range(len(arms)),
        )
        if not (
            d["mode"].eq("speaking" if late else "onset").all()
            and d.groupby([*ID, "method"])["rank"].nunique().eq(1).all()
            and (d["rank"].eq(0) == d.method.eq("original")).all()
            and d[["detail", "softest", "total_move"]].gt(0).all().all()
            and d.softest.le(d.detail).all()
        ):
            raise ValueError("Inconsistent trajectory trial")
    if not (
        d.groupby([*ID, "panel"]).prior.nunique().eq(1).all()
        and d.groupby(ID).tick.nunique().eq(1).all()
        and d.groupby(ID)["mode"].nunique().eq(1).all()
        and d.loc[d.method != "original", "elapsed"].gt(0).all()
        and d.split.eq(d.whole).all()
        and d.context.gt(0).all()
        and np.isfinite(d.select_dtypes("number")).all().all()
    ):
        raise ValueError("Changed committed state or missing measurement")
    if readouts is not None:
        if not path:
            raise ValueError("Readout check requires the trajectory controls")
        from .path_stats import readout_rows

        additional = readout_rows(readouts, d, job)
        eligible = ("position", "hybrid", "stepPose")
    summary = []
    for key in SCANS:
        ids = [*ID, "method"]
        table = d[d.panel == key]
        values = ["tick", *JUMPS, "prior", "after", "returning", "max_open"]
        if not late and not confirm:
            ref = (
                observed[(observed.panel == "raw") & (observed.method != "oracle")]
                if key == "raw"
                else codec[codec.variant == "keep"]
            )
            ctrl = table[table.method.isin(arms[:2])].set_index(ids).sort_index()
            base = ref.set_index(ids).sort_index()
            if not (
                base.index.equals(ctrl.index)
                and np.allclose(base[values], ctrl[values], rtol=1e-5, atol=1e-7)
            ):
                raise ValueError("The control is no longer matched")
        if readouts is not None:
            columns = [
                *ID,
                "method",
                "elapsed",
                *values,
                "total_move",
                "detail",
                "softest",
            ]
            columns.extend(k for k in table if k.startswith(("speed", "accel")))
            table = pd.concat(
                [table[columns], additional[additional.panel == key][columns]],
                ignore_index=True,
            )
        t = table.set_index(ID).sort_index()
        n_shoulders = 32
        if late:
            t, n_shoulders = paired_shoulders(t)
        plain = t[t.method == "original"]
        repair = t[t.method == "repair"]
        if spatial and not late and not confirm:
            baseline = "smallSlope" if path else "halfSlope"
            ref = (
                repeat[(repeat.panel == key) & (repeat.method == baseline)]
                .set_index(ID)
                .sort_index()
            )
            if not ref.index.equals(plain.index) or not np.allclose(
                ref[values], t[t.method == baseline][values], rtol=1e-5, atol=1e-7
            ):
                raise ValueError("The slope replay changed")
        if spatial:
            # A correction may simply postpone the jump. Keep maxima
            # over both correction spans and check all four distributions.
            spans = []
            for tick in (8, 16):
                for term in ("speed", "accel"):
                    spans.append(f"{term}{tick}")
                    if (t[f"{term}{tick}"] < t[f"{term}_next{tick}"]).any():
                        raise ValueError("Missing post-cut motion")
                if (t[f"speed{tick}"] + 1e-7 < t[f"head{tick}"]).any():
                    raise ValueError("Wrong playback interval")
            threshold = min(
                0,
                (repair.after - plain.after).median() / 2,
                (
                    t[t.method == ("upperPath" if path else "aboveSlope")].after
                    - plain.after
                ).median(),
            )
        else:
            threshold = 0
        if anchored:
            threshold = min(
                threshold, (t[t.method == "uniformCode"].after - plain.after).median()
            )
        for arm, a in t.groupby("method"):
            err = continuity(a, plain)
            head = a.head8.quantile(0.95)
            cost = a.elapsed.quantile(0.95)
            delta = (a.after - plain.after).median()
            extra = {}
            if spatial:
                peaks = a[spans].quantile(0.95)
                extra = {
                    **peaks,
                    "overshoot": int((peaks > 1.1 * plain[spans].quantile(0.95)).sum()),
                }
            if path:
                cols = ["detail", "softest", "total_move"]
                gain = a[cols].median() / repair[cols].median()
                extra.update(gain.to_dict())
            if confirm:
                extra.update(
                    {
                        "resume95": a.resume.quantile(0.95),
                        "fallbacks": int((~a.ok8 | ~a.ok16).sum())
                        if arm in eligible
                        else 0,
                    }
                )
            if mixed:
                cover = table.groupby(ID)[["dense8", "dense16"]].min().ge(0).all(axis=1)
                included = cover[cover].index
                extra.update(resume95=a.resume.quantile(0.95), dense_n=len(included))
                for col in ("dense8", "dense16"):
                    extra[col] = (
                        (
                            a.loc[included, col].median()
                            / plain.loc[included, col].median()
                        )
                        if len(included)
                        else np.nan
                    )
            follow = a.returning.median()
            summary.append(
                {
                    "panel": key,
                    "method": arm,
                    "paired": delta,
                    "later": follow,
                    "head95": head,
                    "step": a.change8.median(),
                    "shoulder95": a.torso16.quantile(0.95),
                    "shoulder_n": n_shoulders,
                    "p95": cost,
                    "failed": int(err.values.sum()),
                    **extra,
                    "passes": arm in eligible
                    and (
                        not mixed
                        or extra["resume95"] <= 1.05 * repair.resume.quantile(0.95)
                    )
                    and n_shoulders == 32
                    and (
                        not confirm
                        or (
                            extra["resume95"] <= 1.05 * repair.resume.quantile(0.95)
                            and extra["fallbacks"] == 0
                        )
                    )
                    and extra.get("detail", 1) >= 0.98
                    and extra.get("softest", 1) >= 0.98
                    and extra.get("total_move", 1) >= 0.90
                    and not err.values.any()
                    and head < repair.head8.quantile(0.95)
                    and cost <= 1.05 * repair.elapsed.quantile(0.95)
                    and not extra.get("overshoot")
                    and delta < threshold
                    and follow <= plain.returning.median(),
                }
            )
    return pd.DataFrame(summary)
