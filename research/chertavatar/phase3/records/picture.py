"""Per-session lighting, color, reference and motion comparisons."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2 import analyze

from .common import SUBJECTS, cohort, finished


def verify_flow(table):
    if set(table.job) != {"face", "track", "field", "polish"}:
        raise ValueError("Incomplete temporal consistency screen")
    for job, arms in (
        ("face", ["cue", "balance", "portrait"]),
        ("track", ["balance", "tracked"]),
        ("field", ["balance", "field", "subpixel"]),
        ("polish", ["balance", "fp32", "shrink"]),
    ):
        data = table[table.job == job]
        cohort(data, key=SUBJECTS, method=arms, span=[0, 1, 4])
        if not data.groupby("key").coverage.nunique().eq(1).all():
            raise ValueError("Unpaired flow masks")
    if not (
        table.steps.eq(736)
        & table.coverage.between(0.5, 1.0)
        & (table.span.eq(0) == table.bytes.eq(0))
    ).all():
        raise ValueError("Invalid motion comparison")
    for k in ("warped", "detail", "contrast", "exposure"):
        if (
            not (table[k] >= 0).all()
            or not (table[k + "95"] >= table[k]).all()
            or not np.isfinite(table[k + "95"]).all()
        ):
            raise ValueError("Invalid error or detail")


def appearance(root):
    light = pd.DataFrame(analyze.rows(root / "lightpair", "changes.jsonl"))
    visible = sum((89 + i) % 25 != 24 for i in range(36 * 32))
    keys = list(
        itertools.product(["call02", "call07", "call08", "call10"], ["cue", "balance"])
    )
    if not light.frames.eq(visible).all() or sorted(
        light[["key", "method"]].itertuples(index=False, name=None)
    ) != sorted(keys):
        raise ValueError("Incomplete lighting measurements")
    d = pd.DataFrame(analyze.rows(root / "confirm-sc", "tracks.jsonl", "frames"))
    if d[["corner_step", "corner_detail", "corner_detail_error"]].isna().any().any():
        raise ValueError("Missing stationary patch observations")
    corner = (
        d.groupby(["key", "method"])
        .agg(
            step=("corner_step", "median"),
            step95=("corner_step", lambda x: x.quantile(0.95)),
            detail=("corner_detail", "median"),
            error=("corner_detail_error", "median"),
        )
        .reset_index()
    )
    return {"lighting": light, "corner": corner}


def feature_samples(root, job):
    experiment = finished(root, job)
    p = json.loads((root / job / "protocol.json").read_text())
    info = finished(root, job + "-appearance")
    if (
        info["stride"] != 16
        or info["rows"] != 2 * experiment["n"]
        or info["weights"]["model.safetensors"]
        != "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
        or info["weights"]["config.json"]
        != "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
    ):
        raise ValueError("Wrong feature sampler or weights")
    f = pd.DataFrame(
        analyze.rows(root / (job + "-appearance"), "similarity.jsonl", "rows")
    )
    cohort(f, key=p["portraits"], method=p["arms"], i=range(p["blocks"] * 2))
    if (
        not f.i.eq(0).eq(f.previous.isna()).all()
        or not all(f[k].between(-1.00001, 1.00001).all() for k in ("initial", "source"))
        or not f.previous.dropna().between(-1.00001, 1.00001).all()
    ):
        raise ValueError("Missing feature or invalid cosine similarity")
    return f


def feature_scores(root, job):
    """Aggregate every sixteenth tick without saving crops or embeddings."""
    f = feature_samples(root, job)
    f["tail"] = f.initial.where(f.i.ge((f.i.max() + 1) * 0.8))
    return (
        f.groupby(["key", "method"])
        .agg(
            n=("i", "size"),
            source=("source", "median"),
            start=("initial", "median"),
            start10=("initial", lambda x: x.quantile(0.10)),
            adjacent=("previous", "median"),
            lowest=("previous", "min"),
            last_fifth=("tail", "median"),
        )
        .reset_index()
        .assign(job=job)
    )


CASTS = {
    "color": ["balance", "field", "tint16", "tint32"],
    "color2": ["balance", "cast5", "cast9"],
    "joint": ["balance", "cast5", "joint", "jointRaw"],
    "guide": ["balance", "joint", "range64", "guide"],
}


def color_scores(root):
    tables = []
    controlled = None
    for job, methods in CASTS.items():
        c = pd.DataFrame(analyze.rows(root / job, "color.jsonl", "rows"))
        if finished(root, job)["stride"] != 16:
            raise ValueError("Incompatible color sampling interval")
        cohort(c, key=["call07", "call02"], method=methods, i=range(480))
        if (
            not c.step.isna().eq(c.i.eq(0)).all()
            or not np.isfinite(
                c[["source", "initial", "y", "chroma", "tail", "asymmetry"]]
            )
            .all()
            .all()
        ):
            raise ValueError("Unexpected color track")
        reference = c[c.method.eq("balance")].set_index(["key", "i"]).sort_index()
        if controlled is not None:
            cols = ["source", "initial", "chroma", "tail", "asymmetry", "y"]
            if not np.allclose(controlled[cols], reference[cols], atol=2e-5):
                raise ValueError("Changes in control pixels or scoring")
        controlled = reference
        for label, data in (("full", c), ("last", c[c.i >= 387])):
            d = data.copy()
            if job == "color":
                d["same"] = np.nan
            tables.append(
                d.groupby(["key", "method"])
                .agg(
                    n=("i", "size"),
                    **{
                        a: (a, "median")
                        for a in (
                            "source",
                            "initial",
                            "y",
                            "chroma",
                            "tail",
                            "asymmetry",
                            "step",
                        )
                    },
                    step95=("step", lambda a: a.quantile(0.95)),
                    same=("same", "mean"),
                )
                .reset_index()
                .assign(job=job, panel=label)
            )
    return pd.concat(tables, ignore_index=True)


def verify_color(c):
    if set(c.job) != set(CASTS):
        raise ValueError("Missing color intervention")
    for job, methods in CASTS.items():
        cohort(
            c[c.job == job],
            key=["call02", "call07"],
            method=methods,
            panel=["full", "last"],
        )
    if (
        not c.n.eq(c.panel.map({"full": 480, "last": 93})).all()
        or not c.source.between(-1.00001, 1.00001).all()
        or not c.initial.between(-1.00001, 1.00001).all()
        or not c[c.job == "color2"].same.between(0, 1).all()
        or not c["tail"].ge(c.chroma).all()
        or not c.step95.ge(c.step).all()
    ):
        raise ValueError("Inconsistent color result")


def coded_color(root):
    trials = []
    for job, src in (("guardcast", "face"), ("castpair", "highcast")):
        f = pd.DataFrame(analyze.rows(root / job, "encoded.jsonl", "rows"))
        trials.append(f.assign(job=src))
    finished(root, "highcast", thermal=True)
    if finished(root, "castpair")["pairs"] != 4:
        raise ValueError("Missing review segments")
    cohort(
        pd.DataFrame(analyze.rows(root / "castpair", "segments.jsonl", "pairs")),
        offset=[32 * j for j in (0, 108, 174, 234)],
    )

    def control(job):
        data = pd.DataFrame(analyze.rows(root / job, "blocks.jsonl", "n"))
        return (
            data[data.method == "balance"]
            .set_index("i")
            .sort_index()[["noise", "latent", "sha"]]
        )

    if not control("longface").equals(control("highcast")):
        raise ValueError("Five-minute renderer did not reproduce the underlying video")
    return pd.concat(trials, ignore_index=True)


def verify_coded_color(f):
    if set(f.job) != {"face", "highcast"}:
        raise ValueError("Missing color trial")
    for job, keys, windows in (
        ("face", SUBJECTS, ["all"]),
        ("highcast", ["call02"], ["all", "last"]),
    ):
        d = f[f.job == job]
        cohort(d, key=keys, span=[0, 4], method=["balance", "cast5"], panel=windows)
        expect = np.where(d.panel.eq("last"), 1440, 7373 if job == "highcast" else 737)
        if (
            not d.n.eq(expect).all()
            or not d.same.between(0, d.n).all()
            or not d["bytes"].gt(0).eq(d.span.eq(4) & d.panel.eq("all")).all()
            or not (
                d.loc[d.method.eq("balance"), "n"]
                == d.loc[d.method.eq("balance"), "same"]
            ).all()
            or not d.step95.ge(d.step).all()
            or not d.max_step.ge(d.step95).all()
        ):
            raise ValueError("Unexpected color playback cohort")


def value_control(root, job="readv"):
    finished(root, job, thermal=True)
    fields = ["noise", "sha", "latent", "silence"]

    def fetch(job):
        table = pd.DataFrame(analyze.rows(root / job, "blocks.jsonl", "n"))
        selected = table[table.method == "balance"]
        cohort(selected, portrait=SUBJECTS, i=range(24))
        return selected.set_index(["portrait", "i"])[fields].sort_index()

    equal = fetch("track").eq(fetch(job))
    if not equal.all().all():
        raise ValueError("Important: zero-gain control failed")
    equiv = equal.groupby(level="portrait").sum().rename_axis("key").reset_index()
    if job in ("feedback", "linked"):
        stats = pd.DataFrame(analyze.rows(root / job, "feedback.jsonl"))
        blocks = pd.DataFrame(analyze.rows(root / job, "blocks.jsonl", "n"))
        cohort(blocks, portrait=SUBJECTS, method=FEEDBACK, i=range(24))
        distinct = (
            blocks.groupby(["portrait", "i"])[["latent", "sha"]]
            .nunique()
            .rename_axis(["key", "i"])
            .reset_index()
        )
        verify_feedback(stats, equiv, linked=job == "linked")
        verify_reference_comparison(distinct, linked=job == "linked")
        return {
            job + "_controls": equiv,
            job + "_projection": stats,
            job + "_matches": distinct,
        }
    if job == "prior":
        from ..noise_anchor import repetition

        tr = pd.DataFrame(analyze.rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
        rows = []
        for (key, method), clip in tr.groupby(["key", "method"]):
            clip = clip.sort_values(["i", "j"])
            metrics = repetition(clip[["gap", "head", "shoulder"]], clip.silent)
            rows.append({"key": key, "method": method, **metrics})
        return {"noise_reference": equiv, "noise_repetition": pd.DataFrame(rows)}
    a = json.loads((root / "readv" / "value.json").read_text())
    covered = pd.DataFrame(
        {"layer": range(2, 48, 4), "front": a["matches"][0], "back": a["matches"][1]}
    )
    return {
        "value_reference": equiv,
        "value_matches": covered,
    }


FEEDBACK = ("balance", "encoded", "predicted", "reverse")


def verify_reference_comparison(distinct, *, linked):
    cohort(distinct, key=SUBJECTS, i=range(24))
    if not distinct[["latent", "sha"]].eq(4 if linked else 1).all().all():
        raise ValueError("Wrong number of effective conditions")


def verify_feedback(stats, equiv, *, linked=False):
    if linked and not (
        stats.strength.eq(0.1).all()
        and stats.relative_norm.between(0, 0.0201).all()
        and stats.relative_norm.eq(0).eq(stats.method.eq("balance")).all()
    ):
        raise ValueError("Missing bounded reference projection")
    cohort(stats, key=SUBJECTS, method=FEEDBACK)
    cohort(equiv, key=SUBJECTS)
    if not (
        equiv[["noise", "sha", "latent", "silence"]].eq(24).all().all()
        and stats.fills.eq(1).all()
        and stats.hits.eq(95).all()
        and stats.bypass.eq(0).all()
        and stats["size"].nunique() == 1
        and stats["size"].gt(0).all()
        and stats.gain.between(0, 0.25).all()
        and stats["shift"].between(0, 0.105).all()
        and stats["shift"].eq(0).eq(stats.method.eq("balance")).all()
        and stats.encode_ms.gt(0).eq(stats.method.isin(["encoded", "reverse"])).all()
        and stats.map_ms.ge(0).all()
    ):
        raise ValueError("Unexpected reference, condition strength or coverage")


def repeat_reference(root):
    """Hold the dynamic cue path, RGB and denoised motion fixed."""
    cols = ["noise", "latent", "sha", "full_sha", "silence"]
    frames = []
    for job in ("track", "field", "polish"):
        p = json.loads((root / job / "protocol.json").read_text())
        if p["seed"] != 448712 or p["blocks"] != 24 or not p["use_cues"]:
            raise ValueError("Unexpected confirmation design")
        rows = pd.DataFrame(analyze.rows(root / job, "blocks.jsonl", "n"))
        ref = rows.loc[rows.method == "balance"]
        cohort(ref, portrait=SUBJECTS, i=range(24))
        frames.append(ref.set_index(["portrait", "i"])[cols].sort_index())
    match = frames[0].eq(frames[1]) & frames[0].eq(frames[2])
    if not match.all().all():
        raise ValueError("Second exposure trial changed the underlying reference")
    return match.groupby(level="portrait").sum().rename_axis("key").reset_index()


def local_exposure(root, job="face"):
    if job not in ("face", "track", "field", "polish"):
        raise ValueError("Unknown lighting cohort")
    finished(root, job, thermal=True)
    setup = pd.DataFrame(analyze.rows(root / job, "regions.jsonl"))
    if sorted(setup.key) != sorted(SUBJECTS) or not setup.ms.gt(0).all():
        raise ValueError("Missing exposure calibration")
    methods = (
        ["balance", "tracked"]
        if job == "track"
        else ["balance", "portrait", "align", "robust", "level", "field"]
    )
    if job == "field":
        methods = ["balance", "field", "subpixel"]
    if job == "polish":
        methods = ["balance", "fp32", "shrink"]
    expected = sorted(itertools.product(SUBJECTS, methods))
    jobs = [job + "pair"] if job != "face" else ["facepair", "register", "bias"]
    if job == "field":
        jobs = ["lightmap"]
    if job == "face" and any(
        finished(root, j).get("conditions") != 16 for j in ("register", "bias")
    ):
        raise ValueError("Incomplete registered exposure trial")
    q = {}
    for name, file in (("local_lighting", "changes"), ("face", "faces")):
        frame = pd.concat(
            [pd.DataFrame(analyze.rows(root / j, file + ".jsonl")) for j in jobs]
        )
        visible = sum((89 + i) % 25 != 24 for i in range(24 * 32))
        if (
            sorted(frame[["key", "method"]].itertuples(index=False, name=None))
            != expected
            or not frame.frames.eq(visible).all()
            or not frame.misses.between(0, visible // 10).all()
            or not np.isfinite(
                frame[["median_drift", "drift95", "step", "step95", "max_step"]]
            )
            .all()
            .all()
        ):
            raise ValueError("Incomplete exposure comparison")
        q[name] = frame
    return {**q, "exposure_setup": setup}


def endurance(root, job):
    """Summarize equal first/last 60 s, including every failed detection."""
    finished(root, job, thermal=True)
    x = pd.DataFrame(analyze.rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    p = json.loads((root / job / "protocol.json").read_text())
    if p["blocks"] != 240 or p["arms"] != ["cue", "balance", "portrait"]:
        raise ValueError("Unexpected long-run design")
    # The full grid, latent states and sampler states are checked by long_run.
    ticks = x.i * 32 + x.j * 4
    x["panel"] = np.where(
        ticks < 1500, "start", np.where(ticks >= 32 * 240 - 1500, "end", "middle")
    )
    x["quiet"] = x.gap.gt(0.08).where(x.silent & x.gap.notna()).astype(float)
    x["face"] = x.face_y.abs()
    x["drift"] = x.light.abs()
    return (
        x.groupby(["key", "method", "panel"])
        .agg(
            n=("i", "size"),
            missing=("gap", lambda v: v.isna().sum()),
            quiet_n=("quiet", "count"),
            silent_open=("quiet", "mean"),
            face=("face", "median"),
            light=("drift", "median"),
            corr=("corr", "median"),
            detail=("detail", "median"),
            head=("head", "median"),
            shoulder=("shoulder", "median"),
        )
        .reset_index()
        .assign(job=job)
    )


def iris_trials(root, job):
    """All observations, separated by speech and silence. No identity templates."""
    track = pd.DataFrame(analyze.rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    track["closed"] = (
        track.aperture.lt(0.12).where(track.aperture.notna()).astype(float)
    )
    return (
        track.groupby(["key", "method", "silent"])
        .agg(
            n=("j", "size"),
            eye_seen=("aperture", "count"),
            closed=("closed", "mean"),
            relative_n=("iris_offset", "count"),
            relative=("iris_offset", "median"),
            steps=("iris_motion", "count"),
            step=("iris_motion", "median"),
            step95=("iris_motion", lambda v: v.quantile(0.95)),
            head=("head", "median"),
            shoulder=("shoulder", "median"),
            gap=("gap", "median"),
            gap_spread=("gap", "std"),
        )
        .reset_index()
        .assign(job=job)
    )
