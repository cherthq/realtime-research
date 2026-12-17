"""Check reproducibility before scoring a quiet branch. All inputs are private."""

import itertools
import json

import numpy as np
import pandas as pd

from phase2.analyze import rows

from .attentive import BANDS, STAGES, STEP
from .quiet_history import MIX, READOUTS, REGISTERED, VIEWS
from .regions import PAUSE
from .values import AREAS

ARMS = ("balance", *MIX, *AREAS)
DISPLAY = ("balance", *VIEWS)
TRACKING = ("balance", *REGISTERED)
WATCH = ("balance", *BANDS)
DEPTH = ("balance", *STAGES)
FOCUS = ("balance", "attendMiddle", *PAUSE)
INTERVALS = ("prior", "enter", "late", "restart")
SIZE = dict(zip(INTERVALS, (32, 112, 208, 32), strict=True))


def grid(df, **dims):
    columns = list(dims)
    if sorted(df[columns].itertuples(index=False, name=None)) != sorted(
        itertools.product(*dims.values())
    ):
        raise ValueError("Missing or repeated control, arm, block or frame")


def verify_layout(data):
    """Only aggregate distances and mask misses, never facial landmarks."""
    n = {"start": 24, "early": 88, "late": 208, "restart": 32}
    start = data.panel.eq("start")
    grid(data[start], key=["call02", "call07"], method=["still"], panel=["start"])
    grid(
        data[~start],
        key=["call02", "call07"],
        method=["still", "recent"],
        panel=["early", "late", "restart"],
    )
    if not (
        np.isfinite(data[["dx", "dy", "median", "p95"]]).all().all()
        and data.n.eq(data.panel.map(n)).all()
        and data["median"].between(0, data.p95).all()
        and data.outside.between(0, data.n).all()
        and data.outside_grid.between(0, data.n).all()
    ):
        raise ValueError("Invalid mouth coverage scores")


def validate(root, job, source, arms, *, conditional=()):
    spec = json.loads((root / job / "protocol.json").read_text())
    done = json.loads((root / job / "complete.json").read_text())
    origin = json.loads((root / source / "protocol.json").read_text())
    if (
        done["prefix"] != 76
        or done["checked"] != 124
        or done["thermal_us"] != {"SW": 0, "HW": 0}
        or spec["start"] != 76
        or spec["blocks"] != 48
        or list(arms) != spec["arms"]
        or "balance" not in arms
        or spec["from_run"] != source
        or any(spec[k] != origin[k] for k in ("pcm", "seed", "portraits"))
    ):
        raise ValueError("Unexpected source or incomplete reproduction")
    (who,) = spec["portraits"]
    first = pd.DataFrame(rows(root / source, "blocks.jsonl", "n"))
    ref = first[first.method.eq("balance") & first.i.between(76, 123)].copy()
    ref.i -= 76
    grid(ref, portrait=[who], i=range(48))
    ref = ref.set_index("i")
    d = pd.DataFrame(rows(root / job, "blocks.jsonl", "n"))
    grid(d, portrait=[who], method=arms, i=range(48))
    same = d.method.eq("balance") | d.i.lt(7)
    if (
        not d.noise.eq(d.i.map(ref.noise)).all()
        or not d.silence.eq(d.i.between(4, 43)).all()
        or not d.silence.eq(d.i.map(ref.silence)).all()
        or not d.sha.eq(d.i.map(ref.sha))[same].all()
        or not d.latent.eq(d.i.map(ref.latent))[same].all()
        or not ((d.front > 0) & (d.back > 0)).all()
        or not np.isfinite(d[["front", "back"]]).all().all()
        or d.active[same | d.i.ge(44)].any()
        or not d.loc[
            d.i.between(7, 42) & ~d.method.isin(["balance", *conditional]), "active"
        ].all()
    ):
        raise ValueError(
            "Divergent reference or quiet-only intervention reached speech"
        )
    view = d.method.isin(READOUTS)
    if (
        not d.latent.eq(d.i.map(ref.latent))[view].all()
        or not d.sha.eq(d.i.map(ref.sha))[view & ~d.active].all()
    ):
        raise ValueError(
            "Decoder intervention changed off-window output or model state"
        )
    d["ms"] = d.front + d.back
    d["late"] = d.front.gt(640).astype(int) + d.back.gt(640).astype(int)
    costs = (
        d.groupby(["portrait", "method"])
        .agg(
            n=("i", "size"),
            active=("active", "sum"),
            p50=("ms", "median"),
            p95=("ms", q95),
            front95=("front", q95),
            back95=("back", q95),
            late=("late", "sum"),
        )
        .reset_index()
        .rename(columns={"portrait": "key"})
    )
    tr = pd.DataFrame(rows(root / (job + "-sc"), "tracks.jsonl", "frames"))
    grid(tr, key=[who], method=arms, i=range(48), j=range(8))
    if not tr.silent.eq(tr.i.between(4, 43)).all():
        raise ValueError("Wrong quiet intervals")
    return costs, tr


def q95(v):
    return v.quantile(0.95)


def summarize(tr):
    x = tr.sort_values(["method", "i", "j"]).copy()
    # 32 ticks/block, 8 samples/block. The first sample has no local predecessor.
    skip = (x.i == 0) & (x.j == 0)
    x.loc[skip, ["head", "shoulder", "iris_motion"]] = np.nan
    x["panel"] = np.asarray(INTERVALS)[np.searchsorted([4, 18, 44], x.i, side="right")]
    x["d_gap"] = x.groupby("method").gap.diff().abs()
    x["face"] = x.face_y.abs()
    x["brightness"] = x.light.abs()
    x["open"] = (x.gap > 0.08).where(x.gap.notna()).astype(float)
    x["closed"] = (x.aperture < 0.12).where(x.aperture.notna()).astype(float)
    x["edges"] = x.groupby("method").open.diff().abs().eq(1)
    detail = (
        x.groupby(["key", "method", "panel"])
        .agg(
            n=("i", "size"),
            detected=("gap", "count"),
            gap=("gap", "median"),
            variability=("gap", "std"),
            p95=("gap", q95),
            opened=("open", "sum"),
            switches=("edges", "sum"),
            change=("d_gap", "mean"),
            change95=("d_gap", q95),
            excursion=("gap", lambda s: s.quantile(0.95) - s.quantile(0.05)),
            head=("head", "median"),
            shoulder=("shoulder", "median"),
            corr=("corr", "median"),
            face=("face", "median"),
            brightness=("brightness", "median"),
            detail=("detail", "median"),
            eyes=("closed", "mean"),
            iris=("iris_offset", "median"),
            movement=("iris_motion", "median"),
        )
        .reset_index()
    )
    if not detail.n.eq(detail.panel.map(SIZE)).all():
        raise ValueError("Wrong number of samples")
    return detail


def analyze(root, job="rest", source="longface", arms=ARMS, *, conditional=()):
    costs, tr = validate(root, job, source, arms, conditional=conditional)
    behavior = summarize(tr)
    if arms in (DEPTH, FOCUS):
        # Hold both the untreated and full middle-band outputs fixed.
        old = {
            "depth": "watch",
            "depth2": "watch2",
            "aimrest": "watch",
            "aimrest2": "watch2",
        }[job]
        for name in (job, old):
            x = pd.DataFrame(rows(root / name, "blocks.jsonl", "n"))
            sample = x[x.method.isin(["balance", "attendMiddle"])]
            grid(sample, method=["balance", "attendMiddle"], i=range(48))
            control = sample.set_index(["method", "i"])[
                ["sha", "latent", "noise"]
            ].sort_index()
            if name == job:
                reference = control
            elif not reference.equals(control):
                raise ValueError("A shared conditioning control diverged")
    if arms in (WATCH, DEPTH, FOCUS) or conditional:
        bands = BANDS if arms == WATCH else STAGES
        if arms == FOCUS or conditional:
            bands = {"attendMiddle": BANDS["attendMiddle"]}
        state = json.loads((root / job / "listening.json").read_text())
        if (
            state["audio_equal"] != 192
            or state["video_bytes"] <= 0
            or state["rows"]
            != {k: (b - a) * (2 if k in STEP else 4) for k, (a, b) in bands.items()}
            or state["ms"] <= 0
        ):
            raise ValueError("Incorrect text key / value bank")
        costs["prefill_ms"] = state["ms"]
        costs["extra_mib"] = (
            state["video_bytes"] + state.get("graph_bytes", 0)
        ) / 2**20
        tr["panel"] = np.asarray(INTERVALS)[
            np.searchsorted([4, 18, 44], tr.i, side="right")
        ]
        stats = (
            tr.groupby(["key", "method", "panel"])
            .agg(
                iris_n=("iris_offset", "count"),
                iris95=("iris_offset", q95),
                pose=("bearing", "median"),
                pose95=("bearing", q95),
            )
            .reset_index()
        )
        behavior = behavior.merge(
            stats, on=["key", "method", "panel"], validate="one_to_one"
        )
    return {job + "_cost": costs, job + "_behavior": behavior}
