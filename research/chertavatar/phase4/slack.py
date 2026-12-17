"""How much of the reply could have been visible at real replay dispatch?

The availability table is the scheduled arrival clock, not a measurement
of the precise moment each byte crossed the Python audio buffer. Keep the
wait-until-handoff bound separate from information available to the worker.
"""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort

from .frontier import N

JOBS = ("speakturn", "pack")
PHASES = range(0, 32, 4)
SAMPLES = 1920


def export(root):
    records = []
    digests = {}
    for job in JOBS:
        for turn in rows(root / job, "playback.jsonl", "turns"):
            if turn["mode"] != "joint7":
                continue
            name = turn["name"]
            if not (
                turn["exact"]
                and turn["available_samples"]
                == turn["sent_samples"]
                == SAMPLES * N[name]
                and turn["input_sha"] == digests.setdefault(name, turn["input_sha"])
                and turn["sent_sha"] == turn["input_sha"]
                and not turn["errors"]
            ):
                raise ValueError("Different paced input or dropped PCM")
            events = [x for x in turn["events"] if x["event"] == "sent_speech"]
            packets = [p for p in turn["packets"] if p[2]]
            first = turn["voice_ms"] + turn["context_slot_ms"]
            for x, p in zip(events, packets, strict=True):
                if not (
                    x["prefix_ticks"] == 0
                    and x["epoch"] == p[6] == 2
                    and p[1] == 16
                    and x["sent"] == (p[0] + 16) * SAMPLES
                    and x["samples"] == p[2]
                    and x["requested"] < x["rendered"] <= x["encoded"] <= x["time"]
                ):
                    raise ValueError("Dispatch and delivery disagree")
                records.append(
                    {
                        "job": job,
                        "case": name,
                        "phase": turn["phase"],
                        "at": p[0],
                        "offset": x["response_start"] / SAMPLES,
                        "ticks": x["samples"] / SAMPLES,
                        "requested": first
                        + 1000 * (x["requested"] - events[0]["requested"]),
                        "handoff": 1000 * (x["time"] - x["encoded"]),
                    }
                )
    return {"input_slack": pd.DataFrame(records)}


def reach(schedule, offset, request, gap, delta=0.0, *, oracle=False):
    # A normal 16-tick foreground request observes its own sound plus 7 ticks.
    # At most 16 more fit. Never credit the silence beyond the real answer.
    when = request + delta + (max(0.0, gap - 160) if oracle else 0.0)
    spare = int(np.searchsorted(schedule, when, side="right")) - offset - 23
    return min(16, max(0, spare))


def estimate(load):
    events = load("input_slack")
    a = load("availability")
    ids = ["job", "case", "phase"]
    cohort(events.drop_duplicates(ids), job=JOBS, case=N, phase=PHASES)
    if not (
        np.isfinite(events[["at", "offset", "ticks", "requested", "handoff"]])
        .all()
        .all()
        and events.handoff.ge(0).all()
        and np.isfinite(a.ms).all()
        and a.ms.gt(0).all()
        and a.matches.eq(8).all()
        and set(a["case"]) == set(N)
    ):
        raise ValueError("Unverified schedule or dispatch")
    parts = []
    for (_, case, _), grp in events.groupby(ids):
        ar = a[a["case"] == case]
        offsets = np.arange(0, N[case], 16)
        if not (
            list(ar.tick) == list(range(1, N[case] + 1))
            and ar.ms.is_monotonic_increasing
            and np.array_equal(grp.offset, offsets)
            and np.array_equal(grp.ticks, np.minimum(16, N[case] - offsets))
            and np.array_equal(grp["at"], grp["at"].iat[0] + offsets)
            and (grp["at"].iat[0] - 25) % 16 == 0
            and grp.requested.is_monotonic_increasing
        ):
            raise ValueError("A speech packet or onset is missing")
        for row in grp.itertuples():
            if (row.at - 25) % 32 or row.offset + 23 >= N[case]:
                continue
            grid = ar.ms.to_numpy()
            args = (grid, int(row.offset), row.requested, row.handoff)
            # The event clock can vary a little from the nominal trace.
            if grid[int(row.offset) + 22] > row.requested + 20:
                raise ValueError("Recorded request precedes its required input")
            parts.append(
                {
                    "job": row.job,
                    "case": case,
                    "phase": row.phase,
                    "offset": row.offset,
                    "low": reach(*args, -20),
                    "immediate": reach(*args),
                    "high": reach(*args, 20),
                    "oracle": reach(*args, oracle=True),
                }
            )
    return pd.DataFrame(parts)


def check(load):
    d = estimate(load)
    a = d.melt(
        id_vars=["job", "case", "phase", "offset"], var_name="clock", value_name="extra"
    )
    return a.groupby(["job", "clock"]).extra.agg(
        n="size",
        med="median",
        mean="mean",
        peak="max",
        any_extra=lambda x: x.ge(1).sum(),
        four_more=lambda x: x.ge(4).sum(),
        eight_more=lambda x: x.ge(8).sum(),
        all=lambda x: x.eq(16).sum(),
    )
