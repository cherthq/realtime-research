"""Fixed release pacing on a local 16+7 packet workload."""

import argparse
import time
from pathlib import Path

import numpy as np

PERIOD = 0.640
JOB = {512: "mixsplit", 640: "biggertest"}


def wait_for(due, *, clock=time.perf_counter, pause=time.sleep):
    now = clock()
    while now < due:
        pause(due - now)
        now = clock()
    return now


def readings(root, name, width):
    import json
    from . import tables
    from .checks import require
    from .followup import verify_states

    cfg = json.loads((root / name / "protocol.json").read_text())
    require(
        cfg["width"] == width
        and cfg["metronome"]
        and not cfg["cool"]
        and cfg["look"] == 7
        and cfg["steps"] == 4
        and cfg["modes"] == "fast"
        and cfg["preflight"]
        and cfg["defer"]
        and cfg["seed"] == 314591
        and cfg["mixed"]
        and cfg["blocks"] == 24
        and cfg["open_rest"] == 5,
        "Changed clock conditions",
    )
    if width == 640:
        require(
            cfg["stage_rgb"]
            and cfg["host_cues"] == "overlap1"
            and cfg["warm_extents"]
            and cfg["serial"]
            and cfg["trim"]
            and cfg["packed"],
            "Unsupported 640 transfer",
        )
    else:
        require(
            cfg["resident"] and not cfg["serial"] and not cfg["trim"],
            "Unsupported 512 transfer",
        )
    match = verify_states(root, JOB[width] + ":fast", name + ":fast")
    if width == 640:
        against = verify_states(root, "biggerref:fast", name + ":fast")
        require(
            [match[s] for s in ("n", "rgb", "state")]
            == [against[s] for s in ("n", "rgb", "state")],
            "Different references",
        )
    rows = []
    for item in tables.lines(root / name / "blocks.jsonl"):
        for side, label in enumerate(("front", "back")):
            amount = item[label]
            lag = item["wakeup"][side]
            rows.append(
                dict(
                    job=name,
                    portrait=item["portrait"],
                    side=label,
                    slot=item["i"] * 2 + side,
                    lag=lag,
                    cost=amount,
                    slack=640 - lag - amount,
                )
            )
    return rows, dict(width=width, **match)


def summary(d):
    from .checks import require

    for (job, side), t in d.groupby(["job", "side"]):
        first = side == "front"
        require(
            len(t) == 192
            and t.portrait.nunique() == 8
            and all(
                sorted(s.slot) == list(range(int(not first), 48, 2))
                for _, s in t.groupby("portrait")
            )
            and t.lag.ge(0).all()
            and t.cost.gt(0).all(),
            "Unexpected release or deadline",
        )
        np.testing.assert_allclose(t.lag + t.cost + t.slack, 640, atol=0.002)
        yield dict(
            job=job,
            side=side,
            n=len(t),
            lag95=t.lag.quantile(0.95),
            lag_max=t.lag.max(),
            active=t.cost.median(),
            active95=t.cost.quantile(0.95),
            receipt95=(t.cost + t.lag).quantile(0.95),
            margin=t.slack.min(),
            late=(t.slack < 0).sum(),
        )


def main():
    import pandas as pd
    from . import tables

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs=2)
    a = p.parse_args()
    rows, checks = [], []
    for j, width in zip(a.ids, JOB, strict=True):
        t, m = readings(a.root, j, width)
        rows.extend(t)
        checks.append(m)
    packets = pd.DataFrame(rows)
    results = pd.DataFrame(summary(packets))
    for name, t in (("packets", packets), ("matches", checks), ("service", results)):
        tables.save(a.out / ("paced_half_" + name + ".csv"), t)
    print(pd.DataFrame(checks).to_string(index=False))
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
