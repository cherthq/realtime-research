"""Check paired renders with live and discarded continuation states."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.panels import validated
from phase3.records.common import cohort, finished

from .deferred_trial import METHODS

KEYS = ("case-1-call07", "case-1-call02", "case-2-call07", "case-2-call02")
SHIFTS = (0, 8, 16, 24)


def export(root):
    proof = finished(root, "leaseguard", thermal=True)
    prior = finished(root, "lastguard")
    checked = pd.DataFrame(rows(root / "leaseguard", "guards.jsonl", "guards"))
    baseline = pd.DataFrame(rows(root / "lastguard", "guards.jsonl", "branches"))
    cols = [
        "tail_sha",
        "idle_sha",
        "prefix_exact",
        "cancel_restored",
        "repeat_exact",
        "foreign_rejected",
        "eager_exact",
    ]
    if not (
        proof["graphs"]["replays"] == prior["replays"]
        and proof["graphs"]["eager"] == prior["eager"] > 0
        and proof["graphs"]["restored_copies"] > 0
        and proof["snapshots"]["consumed"] > 0
        and checked.set_index("key")[cols]
        .sort_index()
        .equals(baseline.set_index("key")[cols].sort_index())
    ):
        raise ValueError("Replay after fallback or restore changed")
    folder = root / "lease"
    done = finished(root, "lease", thermal=True)
    cfg = json.loads((folder / "protocol.json").read_text())
    if not (
        (cfg["width"], cfg["height"]) == (512, 384)
        and cfg["seed"] == 5791
        and cfg["seed_offset"] == 0
        and cfg["reuse_history"] == "single"
        and cfg["av_rows"]
        and cfg["freeze_text"]
        and cfg["period_ms"] == 1280
        and cfg["prepared_audio"] == "graph"
        and cfg["cache_schedule"]
        and done["graphs"]["eager"] == 0
        and not done["release"]
    ):
        raise ValueError("Wrong schedule or graph")
    ids = ["key", "shift"]
    fields = [
        "seed",
        "offset",
        "pause",
        "digest",
        "full_sha",
        "latent_sha",
        "noise_sha",
        "first_ticks",
    ]
    truth = pd.DataFrame(validated(root, "stack"))
    truth = (
        truth[truth.key.isin(KEYS) & truth.method.eq("balance")]
        .set_index(ids)[fields]
        .sort_index()
    )
    actual = pd.DataFrame(validated(root, "lease"))
    cohort(actual, key=KEYS, shift=SHIFTS, method=METHODS)
    for m, a in actual.groupby("method"):
        if not truth.equals(a.set_index(ids)[fields].sort_index()):
            raise ValueError(f"{m} differs from earlier result")
    p = pd.DataFrame(rows(folder, "packets.jsonl"))
    p["denoise"] = p.stages.map(lambda s: s["denoise"])
    snap = pd.DataFrame(
        [{"method": m, **stats} for m, stats in done["interventions"].items()]
    )
    return {
        "snapshots": snap,
        "snapshot_guards": checked[["key", *cols[2:]]],
        "snapshot_time": p[
            [*ids, "method", "tick", "ms", "denoise", "allocated", "peak"]
        ],
    }


def assess(snap, guards, packets):
    cohort(snap, method=METHODS)
    cohort(guards, key=KEYS)
    if not guards.drop(columns="key").eq(True).all().all():
        raise ValueError("Safety test failed")
    ids = ["method", "key", "shift"]
    d = packets.sort_values([*ids, "tick"])
    n = d.groupby(ids).size().reset_index(name="n")
    cohort(n, method=METHODS, key=KEYS, shift=SHIFTS)
    if not (
        n.n.mod(2).eq(0).all()
        and n.groupby(["key", "shift"]).n.nunique().eq(1).all()
        and d.tick.eq(16 * d.groupby(ids).cumcount()).all()
        and np.isfinite(d[["ms", "denoise", "peak", "allocated"]]).all().all()
        and d.ms.gt(d.denoise).all()
        and d.denoise.gt(0).all()
        and d.peak.ge(d.allocated).all()
    ):
        raise ValueError("Unpaired schedule or malformed time")
    count = 1 + len(d) // (2 * len(METHODS))
    for trial in snap.itertuples():
        expected = count if trial.method != "balance" else 0
        if not (
            trial.issued == expected == trial.consumed
            and trial.expired + trial.write + trial.read == trial.issued
            and min(trial.expired, trial.write, trial.read) >= 0
            and (trial.method != "retained" or trial.write == expected)
        ):
            raise ValueError(f"Unaccounted transfers {trial}")
    out = snap.set_index("method").copy()
    total = d.groupby([*ids, d.tick // 32]).ms.sum()
    out["total50"] = total.groupby(level="method").median()
    out["total95"] = total.groupby(level="method").quantile(0.95)
    for label, half in (("front", 0), ("back", 16)):
        side = d[d.tick.mod(32).eq(half)].groupby("method")
        out[label + "95"] = side.ms.quantile(0.95)
        out[label + "50"] = side.ms.median()
        out[label + "_solve"] = side.denoise.median()
    out["peakGiB"] = d.groupby("method").peak.max() / 2**30
    out["late"] = d.assign(late=d.ms.gt(640)).groupby("method").late.sum()
    base = out.loc["balance"]
    out["helped"] = (
        out.late.eq(0)
        & out.total50.lt(base.total50)
        & out.total95.lt(base.total95)
        & out.front95.le(base.front95)
    )
    return out


def pressure(root):
    """Require two live older cuts plus a third overwritten by restore."""
    done = finished(root, "overwrite", thermal=True)
    d = pd.DataFrame(rows(root / "overwrite", "overwrite.jsonl", "guards"))
    if done["release"] or done["snapshots"] != {
        "issued": 12,
        "consumed": 12,
        "write": 12,
        "expired": 0,
        "read": 0,
    }:
        raise ValueError("Unexpected overwrite or recovery path")
    return d


def verify_pressure(d):
    cohort(d, key=KEYS)
    if not (
        d.branches.eq(3).all()
        and d.writes.eq(d.branches).all()
        and d.replayed.eq(6).all()
        and d.exact.eq(True).all()
    ):
        raise ValueError("Invalid concurrent commit history")
    return int(d.replayed.sum())
