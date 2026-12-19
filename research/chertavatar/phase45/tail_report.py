"""A matched worst-receipt check on the five-minute local delivery path."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipe_report as pr
from . import tables
from .checks import require
from .intervals import bootstrap
from .heap_report import MIB
from .sink import read


def conditions(long):
    for i, (name, ref) in enumerate(pr.jobs(long).items()):
        order = (
            ("freeze", "observe")
            if i % 2 or name == "sinklong"
            else ("observe", "freeze")
        )
        for policy in order:
            yield name, policy, ref


def load(root, long):
    packets, checks = [], []
    for name, policy, ref in conditions(long):
        job = "tail" + policy + name[4:]
        data = pr.collect(root, job, ref)
        src = root / job
        (monitor,) = tables.lines(src / "observer.jsonl")
        require(
            read(src / "protocol.json")["heap"] == monitor["policy"] == policy
            and monitor["enabled"]
            and monitor["trial"] == 0,
            "Different instrument setting",
        )
        checks.append(
            dict(
                job=name,
                policy=policy,
                peak=read(src / "complete.json")["peak"],
                rss_first=read(src / "process.json")["rss"],
                rss_last=monitor["rss"],
                locked=monitor["locked"],
                startup=monitor["startup"],
                calls=monitor["counts"][2],
                full_ms=monitor["totals"][2],
                spans=json.dumps([a[1:] for a in monitor["events"] if a[0] == 2]),
            )
        )
        packets.append(data.assign(job=name, policy=policy))
    return pd.concat(packets, ignore_index=True), pd.DataFrame(checks)


def summary(packets, checks, long):
    spec = [(job, policy) for job, policy, _ in conditions(long)]
    require(
        list(zip(checks.job, checks.policy)) == spec
        and set(zip(packets.job, packets.policy)) == set(spec),
        "Missing control or process",
    )
    for mode in ("freeze", "observe"):
        list(pr.study(packets[packets.policy == mode], long=long))
    results = []
    for item in checks.itertuples():
        d = packets[(packets.policy == item.policy) & (packets.job == item.job)]
        spans = json.loads(item.spans)
        require(
            (item.locked > 0) == (item.policy == "freeze")
            and item.peak > 0
            and min(item.rss_first, item.rss_last) > 0
            and item.startup >= 0
            and len(spans) == item.calls
            and abs(sum(y for _, y in spans) - item.full_ms) < 0.001,
            "Bad collector record",
        )
        t = d.receive.to_numpy()
        start = (640 * d.slot + d.wake).to_numpy()
        end = start + d.compute.to_numpy()
        overlap = np.zeros(len(t))
        for a, y in spans:
            require(np.isfinite(a + y) and y >= 0, "Invalid sweep")
            elapsed = np.maximum(0, np.minimum(end, a + y) - np.maximum(start, a))
            overlap = np.maximum(overlap, elapsed)
        peak = t.argmax()
        results.append(
            dict(
                job=item.job,
                policy=item.policy,
                peak_mib=item.peak / MIB,
                growth=(item.rss_last - item.rss_first) / MIB,
                init=item.startup,
                full=item.calls,
                full_ms=item.full_ms,
                received=len(t),
                median=np.median(t),
                p95=np.quantile(t, 0.95),
                worst=t[peak],
                slot=peak,
                overlap=overlap[peak],
                over60=int((overlap >= 60).sum()),
                late=int((t > 640).sum()),
                audio=d.audio_late.sum(),
                pictures=d.video_late.sum(),
                lead=640 - max(t),
            )
        )
    return pd.DataFrame(results)


def difference(s):
    a = s[s.policy == "observe"].set_index("job")
    b = s[s.policy == "freeze"].set_index("job")
    require(
        a.index.equals(b.index) and (len(a) == 8 or a.index.tolist() == ["sinklong"]),
        "Broken pairing",
    )
    delta = a.worst - b.worst
    q = b.p95 - a.p95
    memory = max((b.peak_mib - a.peak_mib).max(), (b.growth - a.growth).max())
    ok = bool(
        delta.min() > 0
        and delta.median() > 60
        and q.median() <= 4
        and memory <= 256
        and b.pictures.sum() == 0
        and b.late.sum() == 0
        and b.audio.sum() <= a.audio.sum()
    )
    lo = hi = None
    if len(a) > 1:
        _, lower, upper = bootstrap(delta.to_numpy()[:, None])
        lo, hi = lower[0], upper[0]
    return dict(
        pairs=len(a),
        saved=delta.median(),
        low=lo,
        high=hi,
        minimum=delta.min(),
        p95_change=q.median(),
        extra_mib=memory,
        control_audio=a.audio.sum(),
        changed_audio=b.audio.sum(),
        eligible=ok,
    )


def review(s):
    short = difference(s[s.job != "sinklong"])
    yield short
    if (s.job == "sinklong").any():
        require(short["eligible"], "Long study was not eligible")
        yield difference(s[s.job == "sinklong"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    packets, checks = load(a.root, a.long)
    stats = summary(packets, checks, a.long)
    decision = pd.DataFrame(review(stats))
    for name, data in [("packets", packets), ("events", checks)]:
        data.to_csv(
            a.out / f"tail_{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.8f",
        )
    tables.save(a.out / "tail_times.csv", stats)
    tables.save(a.out / "tail_effect.csv", decision)
    print(
        stats[
            [
                "job",
                "policy",
                "median",
                "p95",
                "worst",
                "slot",
                "overlap",
                "audio",
                "lead",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(decision.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
