"""Output resolution, picture reconstruction and readout comparisons."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2 import analyze

from .. import panels, report
from .common import KEY, SUBJECTS, cohort, finished, pairing

DIRECTION_RUNS = {
    "steer": [40, 88, 132],
    "steerclean": [40, 88, 132],
    "steercheck": [14, 62, 110],
}


def direction_control(root, job="steer"):
    choices = json.loads(panels.CASES.read_text())
    ids = list(dict.fromkeys(c["video_sha"] for c in choices))
    meta = finished(root, job)
    if meta != {
        "clips": ids,
        "n": 216 if job == "steer" else 288,
        "length": 9,
        "starts": DIRECTION_RUNS[job],
    }:
        raise ValueError("Unexpected reference test")
    results = pd.DataFrame(analyze.rows(root / job, "reconstruction.jsonl", "n"))
    results["job"] = job
    verify_direction(results)
    return results


def verify_direction(f):
    (job,) = f.job.unique()
    extra = [] if job == "steer" else ["strengthRaw", "orientedRaw"]
    cohort(
        f,
        case=[1, 2, 3, 4],
        tick=DIRECTION_RUNS[job],
        mode=["cubic", "area", "stress"],
        method=["cubic", "mixed", "tempo5", "noise", "strength", "oriented", *extra],
    )
    a = f[["psnr", "error", "fine", "motion", "edge", "setup"]]
    if not (
        np.isfinite(a).all().all()
        and a.gt(0).all().all()
        and f.groupby("case").setup.nunique().eq(1).all()
    ):
        raise ValueError(
            "Missing shared calibration or invalid reconstruction measurement"
        )
    p = f.set_index(["case", "tick", "mode", "method"])[
        ["psnr", "fine", "motion", "edge"]
    ]
    diff = p.subtract(p.xs("tempo5", level="method"))
    scores = diff.groupby(level="method").median()
    per_clip = diff.groupby(level=["case", "method"]).median()
    counts = (per_clip * np.array([1, -1, -1, 1])).gt(0).groupby(level="method").sum()
    return scores.join(counts.add_suffix("_wins"))


def scale(root):
    finished(root, "wide3", thermal=True)
    finished(root, "wide4", thermal=True)
    finished(root, "wide5", thermal=True)
    for job, width in [("wide6", 640), ("ceiling", 768)]:
        done = finished(root, job, thermal=True)
        p = json.loads((root / job / "protocol.json").read_text())
        if (
            p["width"] != width
            or p["height"] != width * 3 // 4
            or not p["pixels"]
            or p["period_ms"] != 1280
            or not done["replays"]
            or done["eager"]
        ):
            raise ValueError("Changed geometry or missing optimized replay")
    samples = analyze.rows(root / "detailpair", "segments.jsonl", "pairs")
    d = pd.DataFrame([r for x in samples for r in x["display"]])
    expected = set(
        itertools.product(
            ["case-1-call07", "case-1-call02"], [0, 8, 16, 24], ["up512", "native640"]
        )
    )
    if (
        len(d) != len(expected)
        or set(d[KEY].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Incomplete resolution screen")
    return {
        "detail": d,
        "wide": pd.concat(
            [pairing(root, j) for j in ("wide3", "wide4", "wide5", "wide6", "ceiling")]
        ),
        "direction": pd.concat([direction_control(root, j) for j in DIRECTION_RUNS]),
        "wide_repeat": panels.exact_match(
            root, "wide6", "wide5", {"native": "native", "balance": "balance"}
        ).assign(job="wide6"),
    }


def display(root, job="panel"):
    finished(root, job, thermal=True)
    raw = pd.DataFrame(panels.validated(root, job))
    extra = job in {"refine", "texture"}
    methods = ["balance", "mixed5", "cubic5"] + (["tempo5"] if extra else [])
    if job == "texture":
        methods.append("strength5")
    paired = raw[raw.method.isin(methods)]
    if extra:
        first = pd.DataFrame(panels.validated(root, "panel")).set_index(KEY)
        base = paired[paired.method == "balance"].set_index(KEY)
        if (
            not (base.seed - first.loc[base.index, "seed"])
            .eq(50001 if job == "texture" else 30001)
            .all()
        ):
            raise ValueError("Expected a fresh output-head noise stream")
    if (
        paired.groupby(report.KEYS)
        .latent_sha.apply(lambda x: len(set(map(tuple, x))))
        .max()
        != 1
        or len(paired) != len(methods) * 8
    ):
        raise ValueError("Spatial output changed the trajectory")
    codec_job = {
        "texture": "texturecodec",
        "refine": "headcodec",
        "panel": "panelcodec",
    }[job]
    metrics = pd.DataFrame(analyze.rows(root / codec_job, "stats.jsonl", "rows"))
    entries = [
        (r.key, r.shift, r.method, mode)
        for r in paired.itertuples()
        for mode in ("source", "codec")
    ]
    if (
        not metrics.bytes.gt(0).eq(metrics["mode"].eq("codec")).all()
        or sorted(entries)
        != sorted(metrics[KEY + ["mode"]].itertuples(index=False, name=None))
        or metrics.groupby(report.KEYS).n.nunique().max() != 1
    ):
        raise ValueError("Invalid output head codec study")
    heads = pd.DataFrame(analyze.rows(root / job, "heads.jsonl"))
    if (
        len(heads) != 2 * (len(methods) - 1)
        or set(heads.method) != set(methods) - {"balance"}
        or heads.duplicated(["key", "method"]).any()
        or not heads.ms.gt(0).all()
    ):
        raise ValueError("Invalid calibration times")
    return {
        "display": metrics.assign(job=job),
        "head_setup": heads.assign(job=job),
        "display_speed": pairing(root, job),
    }


VAE_DIGEST = "08dea67ed3d35a75da49b056ce2ca59a0e9ce538b429143fb9022c9bd5c3b145"


SURFACE_METHODS = ["stock", "bands", "sharp", "feature", "shrink"]


SURFACE_HOLDOUT = [40, 88, 132]


def verify_sequence(rows):
    cohort(
        rows,
        key=["call02", "call07", "call03", "call04"],
        method=["repeat", "mean", "sequence"],
    )
    a = rows[[f"d{i}" for i in range(4)]]
    if not (
        np.isfinite(rows.select_dtypes("number")).all().all()
        and a.ge(0).all().all()
        and a[rows.method == "repeat"].eq(0).all().all()
        and a[rows.method == "mean"].nunique(axis=1).eq(1).all()
        and rows.psnr.gt(0).all()
        and rows.movement.ge(0).all()
    ):
        raise ValueError("Inconsistent reference sequence")


def sequence_probe(root):
    done = finished(root, "seqprobe")
    if done["weights"] != VAE_DIGEST or done["frames"] != 25:
        raise ValueError("Unexpected reference encoder")
    rows = pd.DataFrame(analyze.rows(root / "seqprobe", "scores.jsonl", "n"))
    verify_sequence(rows)
    return rows


def surface_validation(root, run="surfaceval"):
    record = finished(root, run)
    inputs = json.loads(panels.CASES.read_text())
    independent = list(dict.fromkeys(c["video_sha"] for c in inputs))
    if (
        record["weights"] != VAE_DIGEST
        or record["videos"] != independent
        or len(independent) != 4
        or record["nframes"] != 9
        or record["holdout"] != SURFACE_HOLDOUT
        or record["calibration"] != [0]
    ):
        raise ValueError("Changed sources, holdouts or calibration for the VAE probe")
    data = pd.DataFrame(analyze.rows(root / run, "scores.jsonl", "n"))
    verify_surface(data, validation=True, preserve=run == "drawval")
    return data


def surface_test(root, run="surface"):
    record = finished(root, run)
    if record["weights"] != VAE_DIGEST or record["frames"] != 9:
        raise ValueError("Unexpected VAE reconstruction probe")
    original = {
        r["portrait"]: r["full_sha"]
        for r in analyze.rows(root / "field", "blocks.jsonl", "n")
        if r["method"] == "balance" and r["i"] == 6
    }
    manifest = json.loads((root / "regions" / "regions.json").read_text())
    sources = analyze.rows(root / run, "assets.jsonl")
    if sorted(a["key"] for a in sources) != sorted(SUBJECTS) or any(
        a["source"] != original[a["key"]] or a["png"] != manifest[a["key"]]["sha"]
        for a in sources
    ):
        raise ValueError("Changed reconstruction inputs")
    data = pd.DataFrame(analyze.rows(root / run, "scores.jsonl", "n"))
    verify_surface(data, preserve=run == "draw")
    return data


def verify_surface(frame, *, validation=False, preserve=False):
    methods = SURFACE_METHODS
    if validation:
        methods = methods + ["burst", "subdued", "adaptive"]
    if preserve:
        methods = ["stock", "shrink", "contour", "faint"]
    if validation:
        cohort(
            frame,
            case=[f"case-{k}" for k in range(1, 5)],
            tick=SURFACE_HOLDOUT,
            method=methods,
        )
        stationary = False
    else:
        cohort(frame, key=SUBJECTS, panel=["fit", "moves", "clip"], method=methods)
        stationary = frame.panel == "fit"
    cols = [
        "psnr",
        "fine",
        "middle",
        "err",
        "strength",
        "movement",
        "phase_bias",
        "change",
        "limit",
    ]
    if (
        not np.isfinite(frame[cols]).all().all()
        or (frame[cols] < 0).any().any()
        or not frame["limit"].le(5.0001).all()
        or not frame.loc[frame.method == "stock", "change"].eq(0).all()
        or not frame["movement"].eq(0).eq(stationary).all()
    ):
        raise ValueError("Invalid VAE reconstruction metric")
