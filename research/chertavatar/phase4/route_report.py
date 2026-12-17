"""Exactness, counted query traffic and total renderer cost on the same packets."""

import json
from collections import Counter

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.panels import validated
from phase3.records.common import cohort, finished

from .natural import CASES
from .route import RESTART, ROUTES, choose

ARMS = tuple(ROUTES)
SHAPES = {"plain": 0, "dense": 384, "gather": 18}
JOBS = {"sparse8": RESTART[:1], "sparse32": RESTART}
ID = ["key", "shift", "method"]


def export(root, jobs=tuple(JOBS)):
    """Pair each render with its own interval labels outside measured time."""
    ref = "mouthmap"
    prior = {(r["key"], r["shift"], r["method"]): r for r in validated(root, ref)}
    decisions = {
        (r["key"], r["shift"], r["tick"]): r
        for r in rows(root / ref, "intervals.jsonl")
        if r["method"] == "mouthCue"
    }
    checks, costs, setups = [], [], []
    for job in jobs:
        folder = root / job
        settings = json.loads((folder / "protocol.json").read_text())
        complete = finished(root, job, thermal=True)
        init = complete["interventions"]
        if (
            settings["family"] != job
            or init.get("per_tick", False) != (job == "sparse32")
            or tuple(settings["shifts"]) != JOBS[job]
            or settings["height"] != 384
            or settings["width"] != 512
            or not settings["cue_cache"]
            or settings["swap_cues"]
            or settings["seed_offset"] != 86203
            or settings["seed"] != (12879 if job == "sparse8" else 19403)
            or settings["period_ms"] != 1280
            or complete["release"]
        ):
            raise ValueError("Changed graph experiment")
        seen = Counter()
        replays = Counter()
        messages = rows(folder, "routes.jsonl", "clips")
        packets = pd.DataFrame(rows(folder, "packets.jsonl"))
        if packets.duplicated([*ID, "tick"]).any():
            raise ValueError("Duplicate packet")
        pts = packets.set_index([*ID, "tick"]).ms
        for a, m in zip(validated(root, job), messages, strict=True):
            k, s, arm = (a[x] for x in ID)
            label = "joint0" if arm == "plain" else "mouthCue"
            b = prior[k, s, label]
            if (
                m["key"] != k
                or m["method"] != arm
                or len(a["ms"]) != len(b["ms"])
                or any(
                    a[x] != b[x]
                    for x in (
                        "seed",
                        "offset",
                        "pause",
                        "cut",
                        "first_ticks",
                        "noise_sha",
                    )
                )
            ):
                raise ValueError("Mismatched render")
            record = {"job": job, "key": k, "shift": s, "method": arm}
            checks.append(
                {
                    **record,
                    "full": a["full_sha"] == b["full_sha"],
                    "history": a["latent_sha"] == b["latent_sha"],
                    "window": a["digest"] == b["digest"],
                    "peak_gib": a["peak"] / 2**30,
                }
            )
            prev = None
            for i, (event, ms) in enumerate(zip(m["decisions"], a["ms"], strict=True)):
                profile, code, graph = event
                tick = i * 16
                d = decisions[k, s, tick]
                idle = d["idle"]
                expected = 0 if arm == "plain" else int(idle[0]) + 2 * int(idle[1])
                if (
                    profile != d["profile"]
                    or code != expected
                    or graph != choose(arm, profile, code)
                    or pts[k, s, arm, tick] != ms
                ):
                    raise ValueError("Changed packet, schedule or committed profile")
                costs.append(
                    {
                        **record,
                        "tick": tick,
                        "ms": ms,
                        "mode": graph,
                        "uses": 0 if profile == "quiet" else sum(idle),
                        "front": i % 2 == 0,
                        "change": bool(i % 2 and graph != prev),
                        "rows": SHAPES[graph],
                    }
                )
                prev = graph
                seen[arm] += 1
                replays[graph] += 2
        if dict(seen) != init["calls"] or sum(seen.values()) != len(pts):
            raise ValueError("Different size panels")
        for graph in SHAPES:
            state = complete["variants"][graph]
            warm_halves = 6 if graph == "plain" else 2
            if state["eager"] or state["replays"] != replays[graph] + 2 * warm_halves:
                raise ValueError("Under-counted replays")
            size, ms = init["prime"][graph]
            setups.append(
                {
                    "job": job,
                    "mode": graph,
                    "gib": size / 2**30,
                    "ms": ms,
                    "replays": state["replays"],
                    "restores": state["restored_copies"],
                    "fast": state["fast_continuations"],
                }
            )
        if sum(complete["variants"][g]["replays"] for g in SHAPES) != 2 * (
            len(pts) + 2 * len(ARMS)
        ):
            raise ValueError("Unexpected number of solver calls")
    return {
        name: pd.DataFrame(values)
        for name, values in [
            ("route_exact", checks),
            ("route_time", costs),
            ("route_graphs", setups),
        ]
    }


def verify(checks, packets, graphs, jobs=tuple(JOBS)):
    if any(set(t.job) != set(jobs) for t in (checks, packets, graphs)):
        raise ValueError("Unknown routing job")
    for j in jobs:
        cohort(checks[checks.job == j], key=CASES, shift=JOBS[j], method=ARMS)
        cohort(graphs[graphs.job == j], mode=SHAPES)
    groups = ["job", *ID]
    packet_key = ["job", "key", "shift", "tick"]
    g = packets.groupby(packet_key)
    if not (
        packets.groupby(groups).ngroups == len(checks)
        and g.method.nunique().eq(len(ARMS)).all()
        and g.size().eq(len(ARMS)).all()
        and g.uses.nunique().eq(1).all()
        and packets.uses.isin([0, 1, 2]).all()
        and packets.rows.eq(packets["mode"].map(SHAPES)).all()
        and packets.front.eq(packets.tick.mod(32).eq(0)).all()
        and not packets.duplicated([*groups, "tick"]).any()
        and not packets[packets.front].change.any()
        and np.isfinite(packets.ms).all()
        and packets.ms.gt(0).all()
        and graphs.ms.gt(0).all()
        and checks.peak_gib.gt(0).all()
    ):
        raise ValueError("Corrupt packet schedule")
    ordered = packets.sort_values([*groups, "tick"]).reset_index(drop=True)
    expected = ordered.groupby(groups).cumcount() * 16
    kinds = [
        choose(m, "speaking", int(n > 0))
        for m, n in zip(ordered.method, ordered.uses, strict=True)
    ]
    if (
        not expected.eq(ordered.tick).all()
        or not ordered["mode"].eq(kinds).all()
        or not ordered.change.eq(
            ~ordered.front & ordered["mode"].ne(ordered["mode"].shift())
        ).all()
    ):
        raise ValueError("Inconsistent graph dispatch")
    readings = ordered.groupby(["job", "mode"]).agg(
        measured=("ms", "size"),
        suffix=("front", lambda a: (~a).sum()),
        cross=("change", "sum"),
    )
    data = graphs.set_index(["job", "mode"]).join(readings, validate="1:1")
    warmups = pd.Series(
        data.index.get_level_values("mode").map({"plain": 3, "dense": 1, "gather": 1}),
        index=data.index,
    )
    if (
        not data.replays.eq(2 * data.measured + 4 * warmups).all()
        or not data.restores.eq(data.cross).all()
        or not data.fast.eq(data.suffix - data.cross + warmups).all()
    ):
        raise ValueError("Incomplete graph launch or checkpoint restoration")
    item = ordered.assign(block=ordered.tick // 32)
    key = ["job", "method"]
    blocks = item.groupby([*groups, "block"]).ms.agg(["sum", "size", "max"])
    if blocks["size"].ne(2).any():
        raise ValueError("Missing half")
    guard = checks.groupby(key).agg(
        count=("key", "size"),
        rgb=("full", "sum"),
        history=("history", "sum"),
        window=("window", "sum"),
        peak=("peak_gib", "max"),
    )
    budget = item.groupby(key).agg(
        halves=("ms", "size"),
        rows=("rows", "sum"),
        switched=("change", "sum"),
        late=("ms", lambda a: (a > 640).sum()),
    )
    times = blocks.groupby(key)["sum"].agg(p50="median", p95=lambda a: a.quantile(0.95))
    report = guard.join(budget).join(times)
    costs = item.groupby([*key, "uses", "front"]).ms.agg(
        n="size", median="median", p95=lambda a: a.quantile(0.95)
    )
    return report, costs


def projections(root):
    """Keep profiler names and activation tensors out of the evidence."""
    folder = root / "rowcheck"
    layout = json.loads((folder / "shape.json").read_text())
    done = finished(root, "rowcheck", thermal=True)
    if (
        layout
        != {
            "fn": "AttentionFunction.DEFAULT",
            "query": [1, 384, 4096],
            "key": [1, 1024, 4096],
            "heads": 32,
        }
        or done["release"]
    ):
        raise ValueError("Unexpected text attention implementation")
    x = pd.DataFrame(rows(folder, "read.jsonl"))
    if len(x) != done["rows"]:
        raise ValueError("Incomplete launch experiment")
    kernels = x.pop("kernels")
    x["profile"] = kernels.map(bool)
    x["split"] = kernels.map(lambda names: any("splitkv" in v for v in names))
    return x


def check_projections(x):
    from .row_check import BATCH, SIZES

    cases = {
        "copy": [384],
        "pack": SIZES,
        "batch": BATCH,
        "flash": [18, 384],
        "varlen": [18, 384],
    }
    if set(x["mode"]) != set(cases):
        raise ValueError("Changed launch methods")
    for name, seq in cases.items():
        cohort(
            x[x["mode"] == name],
            n=seq,
            step=[0, 1],
            layer=range(16, 32),
            key=["call02", "call07"],
        )
    prof = (
        x.key.eq("call07")
        & x.step.eq(0)
        & x.layer.eq(16)
        & (x["mode"].eq("copy") | x.n.isin([18, 65, 128, 3, 4, 129, 257, 384]))
    )
    if not (
        x.profile.eq(prof).all()
        and x.split.le(x.profile).all()
        and x["values"].eq(18 * 4096).all()
        and x.different.between(0, x["values"]).all()
        and x.different.mod(1).eq(0).all()
        and np.isfinite(x[["mae", "max"]]).all().all()
        and x.mae.between(0, x["max"]).all()
        and x["max"].eq(0).eq(x.different.eq(0)).all()
        and x[x["mode"].eq("copy")].different.eq(0).all()
    ):
        raise ValueError("Invalid projected attention observations")
    return x.groupby(["mode", "n"]).agg(
        exact=("different", lambda a: a.eq(0).sum()),
        changed=("different", "sum"),
        values=("values", "sum"),
        maximum=("max", "max"),
        mae=("mae", "mean"),
        traced=("profile", "sum"),
        split=("split", "sum"),
    )
