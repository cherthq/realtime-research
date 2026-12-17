"""Test host transfer time against complete render times at 768 by 576."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import panels
from phase3.records.common import cohort, finished, pairing

from .download import METHODS
from .transfer import CASES, LAYOUTS, ROUNDS, sizes

PARTIAL = ("half", "pageHalf", "lockedHalf", "own")
CLIPS = ("case-1-call02", "case-1-call07")
OFFSETS = (0, 8, 16, 24)
STAGE = "readback_and_history"


def micro(root):
    spec = finished(root, "transfer", thermal=True)
    return pd.DataFrame(rows(root / "transfer", "transfer.jsonl", "rows")).assign(
        page=spec["page"]
    )


def audit_micro(samples):
    cohort(samples, width=LAYOUTS, method=CASES, i=range(ROUNDS))
    n = samples.width.map(lambda w: int(np.prod(sizes(w))))
    if not (
        (samples["size"] == np.where(samples.method.isin(PARTIAL), n // 2, n)).all()
        and np.allclose(samples.ms, samples.copy_ms + samples.out_ms, atol=0.00001)
        and np.isfinite(samples.select_dtypes("number")).all().all()
        and samples[["copy_ms", "ms", "page"]].gt(0).all().all()
        and samples[["minor", "out_minor", "out_ms"]].ge(0).all().all()
        and samples.start.eq(16 * (samples.i % 2)).all()
    ):
        raise ValueError("Invalid or unpaired transfer")
    data = samples.assign(fault_share=samples.minor * samples.page / samples["size"])
    return data.groupby(["width", "method"]).agg(
        transfer=("copy_ms", "median"),
        release=("out_ms", "median"),
        p50=("ms", "median"),
        p95=("ms", lambda x: x.quantile(0.95)),
        minor=("minor", "median"),
        share=("fault_share", "median"),
        output_minor=("out_minor", "median"),
    )


def export(root):
    folder = root / "download"
    done = finished(root, "download", thermal=True)
    cfg = json.loads((folder / "protocol.json").read_text())
    if not (
        (cfg["width"], cfg["height"]) == (768, 576)
        and cfg["seed"] == 911
        and cfg["seed_offset"] == 0
        and cfg["period_ms"] == 1280
        and cfg["rest_ms"] == 1500
        and cfg["reuse_history"] == "single"
        and cfg["prepared_audio"] == "graph"
        and cfg["freeze_text"]
        and cfg["cache_schedule"]
        and cfg["av_rows"]
        and done["graphs"]["eager"] == 0
        and not done["release"]
    ):
        raise ValueError("Wrong transfer settings")
    specs = []
    for k, v in done["interventions"].items():
        a, b, p = v["count"]
        specs.append(
            {
                "method": k,
                "first": a,
                "second": b,
                "pairs": p,
                "bytes": v["bytes"],
                "resident": v["resident"],
                "setup": v["setup"],
            }
        )
    inputs = [
        "seed",
        "offset",
        "pause",
        "digest",
        "full_sha",
        "latent_sha",
        "noise_sha",
        "first_ticks",
    ]
    base = pd.DataFrame(panels.validated(root, "ceiling"))
    base = (
        base[base.method == "balance"].set_index(["key", "shift"]).sort_index()[inputs]
    )
    trial = pd.DataFrame(panels.validated(root, "download"))
    cohort(trial, key=CLIPS, shift=OFFSETS, method=METHODS)
    for _, group in trial.groupby("method"):
        actual = group.set_index(["key", "shift"]).sort_index()[inputs]
        if not actual.equals(base):
            raise ValueError("Input, history or output changed in transfer")
    pairing(root, "download")
    packets = pd.DataFrame(rows(folder, "packets.jsonl"))
    packets["copy_ms"] = packets.stages.map(lambda r: r[STAGE])
    history = []
    for job, width in [("packed512", 512), ("packed640", 640), ("ceiling", 768)]:
        data = [t["stages"][STAGE] for t in rows(root / job, "packets.jsonl")]
        history.append(
            {
                "job": job,
                "width": width,
                "n": len(data),
                "min_ms": min(data),
                "median": np.median(data),
                "p95": np.quantile(data, 0.95),
                "peak_ms": max(data),
                "over10": sum(t > 10 for t in data),
            }
        )
    return {
        "transfer": micro(root),
        "readback": pd.DataFrame(history),
        "download": packets[["key", "shift", "method", "tick", "copy_ms", "ms"]],
        "download_setup": pd.DataFrame(specs),
    }


def audit_download(data, setup):
    cohort(setup, method=METHODS[1:])
    if not (np.isfinite(setup.setup).all() and setup.setup.gt(0).all()):
        raise ValueError("Invalid preparation")
    for r in setup.itertuples():
        factor = 1 if r.method == "locked" else 3
        expected = 32 * 90 if r.method == "locked" else 16 * (90 + r.pairs)
        if not (
            r.first + r.pairs == r.second == 45
            and r.first >= 0
            and r.pairs >= 0
            and r.resident == factor * int(np.prod(sizes(768)))
            and r.bytes == expected * int(np.prod(sizes(768)[1:]))
        ):
            raise ValueError("Incorrect or unaccounted transfer")
    idx = ["key", "shift", "method"]
    ticks = data.sort_values([*idx, "tick"])
    counts = ticks.groupby(idx).size()
    cohort(counts.reset_index(name="n"), key=CLIPS, method=METHODS, shift=OFFSETS)
    if not (
        counts.groupby(level=["key", "shift"]).nunique().eq(1).all()
        and counts.mod(2).eq(0).all()
        and counts.sum() == len(METHODS) * 88
        and (ticks.tick == 16 * ticks.groupby(idx).cumcount()).all()
        and np.isfinite(data.ms).all()
        and data.ms.gt(data.copy_ms).all()
        and data.copy_ms.gt(0).all()
    ):
        raise ValueError("Broken or incomplete packet clock")
    speed = (
        data.assign(late=data.ms > 640)
        .groupby("method")
        .agg(
            p50=("copy_ms", "median"),
            p95=("copy_ms", lambda x: x.quantile(0.95)),
            late=("late", "sum"),
        )
    )
    speed["front95"] = data[data.tick % 32 == 0].groupby("method").ms.quantile(0.95)
    seq = data.groupby([*idx, data.tick // 32]).ms.sum()
    speed["block50"] = seq.groupby(level="method").median()
    speed["block95"] = seq.groupby(level="method").quantile(0.95)
    ref = speed.loc["balance"]
    speed["on_time"] = (
        speed.late.eq(0) & speed.block50.lt(ref.block50) & speed.block95.lt(ref.block95)
    )
    return speed
