"""Compare Python scheduling with identical release clocks on the H100."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .checks import require
from . import coexist_report, tables

SPIKES = {"front": 520, "back": 392, "whole": 530}
MIB = 1024**2


def rows(root, job):
    packets, proof = coexist_report.read(root, job)
    require(proof["test"] == "bursts", "Only use the finite burst test")
    policy = json.loads((root / job / "protocol.json").read_text())["heap"]
    stats = tables.lines(root / job / "observer.jsonl")
    require(len(stats) == 16, "Missing process trace")
    events = []
    for k, item in enumerate(stats):
        require(
            item["trial"] == k and item["policy"] == policy and item["enabled"],
            "Invalid GC trace",
        )
        events.append(
            dict(
                job=job,
                trial=k,
                policy=policy,
                rss=item["rss"],
                active=item["active"],
                locked=item["locked"],
                startup=item["startup"],
                young=item["counts"][0],
                middle=item["counts"][1],
                full=item["counts"][2],
                young_ms=item["totals"][0],
                middle_ms=item["totals"][1],
                full_ms=item["totals"][2],
                spans=json.dumps(item["events"], separators=(",", ":")),
            )
        )
    return (
        pd.DataFrame(packets).assign(job=job),
        pd.DataFrame(events),
        dict(job=job, policy=policy, **proof),
    )


def annotate(d, stats):
    require(
        stats.trial.tolist() == list(range(16))
        and stats.startup.nunique() == 1
        and stats[["rss", "active"]].gt(0).all().all()
        and stats[
            ["young", "middle", "full", "young_ms", "middle_ms", "full_ms", "startup"]
        ]
        .ge(0)
        .all()
        .all()
        and stats.locked.gt(0).eq(stats.policy == "freeze").all(),
        "Collection policy changed",
    )
    d = d.copy()
    d["sweep"] = 0.0
    d["overlap"] = 0.0
    overall = 0
    for obs in stats.itertuples():
        sweep = []
        last = -np.inf
        for gen, t, duration in json.loads(obs.spans):
            require(
                gen in (0, 1, 2)
                and duration >= 0
                and np.isfinite(t + duration)
                and t >= last - 0.001,
                "Invalid collection clock",
            )
            last = t + duration
            if gen == 2:
                sweep.append((t, t + duration))
        require(
            len(sweep) == obs.full
            and abs(sum(b - a for a, b in sweep) - obs.full_ms) < 0.001,
            "Lost collection event",
        )
        if not sweep:
            continue
        idx = d.trial.eq(obs.trial)
        points = (d.release + d.queue).to_numpy()
        end = points + d.service.to_numpy()
        for a, b in sweep:
            v = np.maximum(0, np.minimum(end, b) - np.maximum(points, a))
            d.loc[idx, "sweep"] += v[idx]
            d.loc[idx, "overlap"] = np.maximum(d.loc[idx, "overlap"], v[idx])
        overall += obs.full_ms
    require(d.sweep.sum() <= overall + 0.02, "Overlap exceeds the event length")
    d["spike"] = d.service > d.part.map(SPIKES)
    d["pause"] = d.overlap >= 60
    d["after"] = d.pause.groupby([d.trial, d.i // 6]).cummax()
    return d


def measured(d, h, proof):
    cost = d.queue + d.service
    spikes = int(d.spike.sum())
    hits = int((d.pause & d.spike).sum())
    require(
        len(d) == proof.n == 1152
        and proof.exact == 768
        and d.late.sum() == proof.late
        and proof.writes == proof.consumed == 192
        and h.policy.eq(proof.policy).all()
        and d.test.eq("bursts").all(),
        "Changed workload",
    )
    track = {
        "job": proof.job,
        "policy": proof.policy,
        "init": h.startup.iloc[0],
        "spikes": spikes,
        "matched": hits,
        "overlaps": int(d.pause.sum()),
        "affected": int((d.late & d.after).sum()),
        "late": proof.late,
        "peak_mib": proof.peak / MIB,
        "host_growth": (h.rss.iloc[-1] - h.rss.iloc[0]) / MIB,
        "live_growth": (h.active.iloc[-1] - h.active.iloc[0]) / MIB,
        "full": h.full.sum(),
        "full_ms": h.full_ms.sum(),
        "peak_pause": d.overlap.max(),
        "margin": (d.limit - cost).min(),
    }
    return track


def gate(record, control):
    if record["policy"] == "observe":
        return (
            "explore"
            if record["spikes"] >= 3 and 2 * record["matched"] >= record["spikes"]
            else "stop"
        )
    if any(
        record[k] - control[k] > 256 for k in ("peak_mib", "host_growth", "live_growth")
    ):
        return "stop"
    if record["late"] == 0:
        return "confirm"
    if record["policy"] == "sweep" and record["overlaps"] > 0:
        return "freeze"
    return "stop"


def analyze(trace, obs, proofs):
    keys = proofs.job.tolist()
    require(
        set(keys) == set(obs.job) == set(trace.job) and len(keys) == len(set(keys)),
        "Mismatched collection runs",
    )
    require(keys and proofs.iloc[0].policy == "observe", "Missing first control")
    cost = []
    summaries = []
    for proof in proofs.itertuples():
        h = obs[obs.job.eq(proof.job)]
        d = annotate(trace[trace.job.eq(proof.job)], h)
        s = list(coexist_report.summary(d))
        cost.extend(dict(job=proof.job, policy=proof.policy, **row) for row in s)
        info = measured(d, h, proof)
        info["gate"] = gate(info, summaries[0] if summaries else None)
        summaries.append(info)
    require(summaries and summaries[0]["policy"] == "observe", "Missing observation")
    path = ["observe"]
    for j in range(1, len(summaries)):
        prev = summaries[j - 1]
        if j >= 3 and path[-2] == path[-1] and path[-1] != "observe":
            path.append("observe")
        elif prev["gate"] == "explore" and j == 1:
            path.append("sweep")
        elif prev["gate"] == "freeze":
            path.append("freeze")
        elif prev["gate"] == "confirm":
            path.append(prev["policy"])
        else:
            raise ValueError("Stop condition passed")
        require(summaries[j]["policy"] == path[-1], "Invalid treatment order")
    return summaries, cost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    packet, stats, proof = zip(*(rows(a.root, j) for j in a.jobs), strict=True)
    d = pd.concat(packet, ignore_index=True)
    h = pd.concat(stats, ignore_index=True)
    r = pd.DataFrame(proof)
    records, cost = analyze(d, h, r)
    for name, df in [("packets", d), ("events", h), ("matches", r)]:
        df.to_csv(
            a.out / f"heap_{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.8f",
        )
    tables.save(a.out / "heap_summary.csv", records)
    tables.save(a.out / "heap_parts.csv", cost)
    print(pd.DataFrame(records).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
