"""Account separately for storage, transfer and service at a silent fork."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from .natural import PORTRAITS

ARMS = ("hot", "demand", "ahead")


def export(root):
    finished(root, "paged", thermal=True)
    spec = json.loads((root / "paged" / "protocol.json").read_text())
    if tuple(spec["arms"]) != ARMS or spec["pairs"] != 5:
        raise ValueError("Changed startup table")
    return {
        k: pd.DataFrame(rows(root / "paged", k + ".jsonl"))
        for k in ("allocated", "moves")
    }


def verify(d, x):
    cohort(d, key=PORTRAITS)
    cohort(x, key=PORTRAITS, method=ARMS, tick=range(25, 186, 16))
    mid = (x.tick - 25).mod(32).eq(16)
    issued = mid & x.method.ne("hot")
    ready = mid & x.method.eq("ahead")
    if not (
        d.pages.eq(5).all()
        and d.tensors.gt(0).all()
        and d.post_evict.all()
        and np.isfinite(d.drop(columns="key")).all().all()
        and d[["resident", "kept", "prime", "pack", "pinned", "freed"]]
        .gt(0)
        .all()
        .all()
        and (d.freed >= 0.98 * (d.resident - d.kept)).all()
        and d.kept.lt(d.resident).all()
        and np.isfinite(x.drop(columns=["key", "method"])).all().all()
        and x[["first", "next_ms", "wire", "lead_ms"]].gt(0).all().all()
        and x.decoded.eq(x.tick + 32).all()
        and x.rebuilds.eq(0).all()
        and x.exact.all()
        and x.copies.eq(issued).all()
        and x.hit.eq(ready).all()
        and x.stage.ge(0).all()
        and x.stage.gt(0).eq(ready).all()
    ):
        raise ValueError("Wrong branch, memory or copy count")
    onsets = x[mid].copy()
    onsets["serial"] = onsets["first"] + onsets.stage
    return onsets.groupby("method")[["first", "stage", "serial", "next_ms"]].agg(
        ["median", "max"]
    )


PACING = {
    "prefix": "page",
    "labels": {"demand7": "joint7", "ahead7": "joint7"},
    "modes": ("joint7", "demand7", "ahead7"),
}


def dispatch(root, *, pacing=PACING):
    from . import warm

    prefix = pacing["prefix"]
    data = warm.export(root, **pacing)
    entries = []
    for job in (prefix + "turn", prefix + "cut"):
        off = json.loads((root / job / "offload.json").read_text())
        if not (
            off["kept"] < 0.1 * off["resident"]
            and off["freed"] >= 0.98 * (off["resident"] - off["kept"])
        ):
            raise ValueError("Excess GPU reservation in dispatch")
        for r in rows(root / job, "playback.jsonl", "turns"):
            reports = [e for e in r["events"] if e["event"] == "page_request"]
            if r["mode"] == "joint7":
                if reports:
                    raise ValueError("Load in control")
                continue
            (item,) = reports
            values = {
                k: item[k]
                for k in (
                    "predicted",
                    "actual",
                    "ms",
                    "transfer",
                    "queue_ms",
                    "lead",
                    "copies",
                    "hits",
                    "speech",
                )
            }
            entries.append(
                {
                    "case": r["name"],
                    "mode": r["mode"],
                    "phase": r["phase"],
                    "job": job,
                    **values,
                }
            )
    return {**data, prefix + "_signals": pd.DataFrame(entries)}


def overlap(turns, cuts, sound, movies, signals):
    from . import warm

    stats = warm.compare(turns, cuts, sound, movies, **PACING)
    for job, groups, phases in (
        ("pageturn", warm.SOURCES, range(0, 32, 4)),
        ("pagecut", ["answer"], warm.CUTS),
    ):
        cohort(
            signals[signals.job == job],
            case=groups,
            mode=["demand7", "ahead7"],
            phase=phases,
        )
    keys = ["job", "case", "phase"]
    issued = signals.predicted.ne(-1)
    hit = signals.hits.eq(1)
    expected = signals.actual.isin(range(41, 170, 32))
    if not (
        len(signals) == 64
        and np.isfinite(signals.select_dtypes("number")).all().all()
        and signals.ms.gt(0).all()
        and signals[["transfer", "queue_ms"]].ge(0).all().all()
        and signals.transfer.gt(0).eq(issued).all()
        and signals.loc[issued, "mode"].eq("ahead7").all()
        and signals.loc[issued, "predicted"].isin(range(41, 170, 32)).all()
        and hit.eq(issued & signals.actual.eq(signals.predicted)).all()
        and signals.hits.isin([0, 1]).all()
        and signals.copies.eq(
            issued.astype(int) + expected.astype(int) - signals.hits
        ).all()
    ):
        raise ValueError("Missing or inconsistent staging evidence")
    result = []
    for j in ("pageturn", "pagecut"):
        obs = signals[signals.job == j]
        front = obs[obs["mode"] == "ahead7"].set_index(keys)
        base = obs[obs["mode"] == "demand7"].set_index(keys).loc[front.index]
        moved = front.actual.ne(base.actual)
        use = front.hits.eq(1) & ~moved & front.speech & base.speech
        pred = front.transfer.gt(0)
        complete = front.lead.ge(0)
        result.append(
            {
                "job": j,
                "predicted": pred.sum(),
                "used": front.hits.sum(),
                "finished": (front.hits.eq(1) & complete).sum(),
                "different": moved.sum(),
                "matched": use.sum(),
                "copy": front.transfer[pred].median(),
                "ahead_service": front.ms[use].median(),
                "saved": (base.ms - front.ms)[use].median(),
                "on_demand": base.ms[use].median(),
                "extra": front.transfer.sum() / len(front),
            }
        )
    return stats, pd.DataFrame(result)
