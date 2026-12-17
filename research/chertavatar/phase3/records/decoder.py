"""Temporal decoder support, boundary rollouts and oracle controls."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2 import analyze

from .. import overlap, padding
from .common import SUBJECTS, cohort, finished


def decode(root, job="decode2"):
    finished(root, job, thermal=True)
    d = pd.DataFrame(analyze.rows(root / job, "layout.jsonl"))
    key = ["method", "part", "case", "rep", "graph"]
    check = d[key].drop_duplicates()
    expected = set(
        itertools.product(
            ["stock", "channel" if job == "decode2" else "halo"],
            [0, 16],
            range(4),
            range(3),
            [True, False],
        )
    )
    if (
        len(check) != len(d)
        or set(check.itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Incomplete decoder timing panel")
    return (
        d.groupby(["method", "part", "graph"])
        .agg(
            n=("ms", "size"),
            p50=("ms", "median"),
            p95=("ms", lambda x: x.quantile(0.95)),
            different=("changed", lambda x: x.gt(0).sum()),
            mae=("mae", "median"),
            maximum=("max", "max"),
        )
        .reset_index()
        .assign(job=job)
    )


def calibration_checks(root):
    records = []
    digests = []
    for job in ("calibrate", "calibrate2"):
        result = json.loads((root / job / "calibration.json").read_text())
        digests.append(result["hashes"])
        shapes = result["sizes"]
        channels = shapes["cycle"][1]
        if not (
            result["fields"] == 12
            and result["seed"] == 14879
            and np.isfinite(result["ms"])
            and result["ms"] > 0
            and channels > 0
            and set(shapes) == set(result["hashes"]) == {"cycle", "deltas", "context"}
        ):
            raise ValueError("Wrong synthetic calibration")
        for i, variant in enumerate(("cycle", "deltas", "context"), 1):
            if shapes[variant] != [8, channels * i, 48]:
                raise ValueError("Wrong subpixel projection")
            records.append(
                {
                    "job": job,
                    "method": variant,
                    "ms": result["ms"],
                    "inputs": channels * i,
                    "parameters": np.prod(shapes[variant]),
                    "fields": result["fields"],
                }
            )
    return pd.DataFrame(records).assign(repeated=digests[0] == digests[1])


DECODER_SERIES = (
    "reference",
    "reference2",
    "edges",
    "edges2",
    "calibrate",
    "calibrate2",
    "selfcal",
    "selfcal2",
    "overlap",
    "overlap2",
    "dual",
    "dual2",
)


def decoder_design(job):
    if job not in DECODER_SERIES:
        raise ValueError("Unknown reference job")
    people = (
        ["call06", "call03", "call09", "call04"]
        if job.endswith("2")
        else ["call02", "call07", "call08", "call10"]
    )
    if job.startswith(("calibrate", "selfcal")):
        arms = (
            "window",
            "match",
            "cycle",
            "deltas",
            "dampedDelta",
            "stateDelta",
            "lightDelta",
        )
    elif job.startswith("dual"):
        arms = overlap.CONDITIONAL
    elif job.startswith("overlap"):
        arms = overlap.ARMS
    elif job.startswith("edges"):
        arms = padding.ARMS
    else:
        arms = ("window", "match", "linear", "relax", "carry", "repeat", "damped")
    return people, arms


def startup_fits(root):
    summary = []
    for job in ("selfcal", "selfcal2"):
        f = pd.DataFrame(analyze.rows(root / job, "fit.jsonl"))
        cohort(f, key=decoder_design(job)[0])
        for item in f.itertuples():
            shapes = item.sizes
            dim = shapes["cycle"][1]
            if (
                item.captures != 3
                or not np.isfinite(item.ms)
                or item.ms <= 0
                or not dim > 0
                or set(shapes) != set(item.hashes)
                or shapes
                != {
                    "cycle": [8, dim, 48],
                    "deltas": [8, dim * 2, 48],
                    "context": [8, dim * 3, 48],
                }
            ):
                raise ValueError("Incomplete startup fit")
            summary.append(
                {
                    "job": job,
                    "key": item.key,
                    "captures": item.captures,
                    "ms": item.ms,
                    "inputs": dim,
                    "id": item.hashes["cycle"],
                }
            )
    frame = pd.DataFrame(summary)
    if frame.id.nunique() != 8:
        raise ValueError("A fitted layer was reused across portraits")
    return frame.drop(columns="id")


def continuity(root, job):
    """No quality claim from a small seam score if the interior got worse."""
    second = job.endswith("2")
    edge = job.startswith("edges")
    finished(root, job, thermal=True)
    path = root / job
    specification = json.loads((path / "protocol.json").read_text())
    people, arms = decoder_design(job)
    calibrated = job.startswith(("calibrate", "selfcal"))
    if (
        specification["portraits"] != people
        or specification["arms"] != list(arms)
        or specification["blocks"] != 6
        or specification["seed"] != (94721 if second else 17421)
    ):
        raise ValueError("Unexpected decoder reference design")
    p = pd.DataFrame(analyze.rows(path, "paths.jsonl"))
    cohort(p, key=people)
    if p.latent.nunique() != 4 or p.reference.nunique() != 4:
        raise ValueError("Duplicate reference trajectory")
    data = pd.DataFrame(analyze.rows(path, "reference.jsonl", "rows"))
    time = pd.DataFrame(analyze.rows(path, "cost.jsonl"))
    cohort(data, key=people, method=arms, tick=range(192))
    cohort(time, key=people, method=arms)
    if edge or calibrated or job.startswith(("overlap", "dual")):
        base = root / ("reference2" if second else "reference")
        original = pd.DataFrame(analyze.rows(base, "paths.jsonl"))
        if not original.sort_values("key").equals(p.sort_values("key")):
            raise ValueError("Padding study changed the uncut path")

        def hashes(x):
            return (
                x[x.method.isin(["window", "match"])]
                .set_index(["key", "method"])["hash"]
                .to_dict()
            )

        if hashes(pd.DataFrame(analyze.rows(base, "cost.jsonl"))) != hashes(time):
            raise ValueError("Unmodified decoder outputs must agree")
    if (
        data.groupby(["key", "tick"]).true_motion.nunique().ne(1).any()
        or not np.isfinite(data.drop(columns=["method", "key"])).all().all()
        or not np.isfinite(time.ms).all()
        or not time.ms.gt(0).all()
    ):
        raise ValueError("Different reference or incomplete measurements")
    middle = data[data.tick.between(32, 159)].copy()
    middle["phase"] = middle.tick % 32
    # Average each position over all four interior blocks. Results stay
    # paired by portrait, so no individual frame data need be published.
    scores = (
        middle.drop(columns="tick")
        .groupby(["key", "method", "phase"])
        .mean()
        .reset_index()
    )
    return scores.merge(
        time[["key", "method", "ms"]], on=["key", "method"], validate="many_to_one"
    ).assign(job=job)


def confirm_grid(load):
    t = load("virtual")
    for panel, count, delays, modes in [
        (
            "screen",
            128,
            [
                "normal",
                "provider",
                "gpu",
                "receipt",
                "combined40",
                "combined80",
                "later3",
            ],
            ["carry7", "inset7", "budget7", "lead7", "guard7", "safe7", "recent7"],
        ),
        (
            "confirm",
            192,
            [
                "normal",
                "provider",
                "wire80",
                "wire120",
                "combined120",
                "later4",
                "later5",
            ],
            ["carry7", "recent7"],
        ),
    ]:
        x = t[t.panel == panel]
        cohort(x, challenge=delays, mode=modes)
        if (
            not x.n.eq(count).all()
            or not x.new_stalls.le(x.stalls).all()
            or not (x.earlier + x.later).le(x.n).all()
            or not x.p95.ge(x["median"]).all()
        ):
            raise ValueError("Invalid clock statistics")
    ref = load("reference")
    if set(ref.job) != set(DECODER_SERIES):
        raise ValueError("Incomplete decoder series")
    overlap = load("overlap_fit")
    cohort(overlap, key=SUBJECTS)
    if not (overlap.captures.eq(3).all() and overlap.ms.gt(0).all()):
        raise ValueError("Invalid startup overlap fit")
    calibration = load("calibration")
    cohort(
        calibration,
        job=["calibrate", "calibrate2"],
        method=["cycle", "deltas", "context"],
    )
    if not calibration.fields.eq(12).all():
        raise ValueError("Unexpected number of procedural sequences")
    for job in DECODER_SERIES:
        people, arms = decoder_design(job)
        d = ref[ref.job == job]
        cohort(d, key=people, method=arms, phase=range(32))
        if not d.groupby(["key", "phase"]).true_motion.nunique().eq(1).all():
            raise ValueError("Not the same continuous target")
    base = ref[ref.method.isin(["window", "match"])]
    paired = base.groupby(["key", "method", "phase"])
    if (
        not paired.size().eq(len(DECODER_SERIES) // 2).all()
        or paired[["true_motion", "luma", "mse", "temporal", "high_shift"]]
        .nunique()
        .max()
        .max()
        != 1
    ):
        raise ValueError("The repeated decoder arms changed")
    b = load("bands")
    cohort(b, key=["case-1-call02", "case-1-call07"], band=b.band.unique())
    if not b.groupby("band").selected.nunique().eq(1).all():
        raise ValueError("Different anchor selection across subjects")
