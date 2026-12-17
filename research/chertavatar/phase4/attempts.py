"""Count discarded encodes separately from restarts on the delivered GOP."""

from collections import Counter

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort
from phase3.records.playout import playback

from .waiting import PACKET, SOURCES
from .warm import CUTS

REPLAY = {
    "source7": "source7",
    "exact7": "exact7",
    "after7": "source7",
    "defer7": "exact7",
}
GRID = {
    200: (
        (1000, 6, 7, 8, 9),
        (25, 50, 80),
        {0.48: 0.56, 0.33: 0.21},
        ("normal", "gpu", "receipt", "later4"),
    ),
    120: (
        (1000, 7),
        (20, 45, 70),
        {0.54: 0.48, 0.356: 0.235},
        ("normal", "combined120", "provider", "later5", "wire120"),
    ),
}


def grid(frame, packet):
    """Summarise paired deltas, preserving exact denominators for the CI audit."""
    leads, costs, profiles, conditions = GRID[packet]
    cohort(
        frame,
        mode=("joint7", "paced7"),
        phase=range(32),
        lead=leads,
        challenge=conditions,
        front=profiles,
        codec_ms=costs,
        packet_ms=[packet],
    )
    if not (
        frame.front.map(profiles).eq(frame.suffix).all()
        and frame.abandoned.eq(frame.idle_discard).all()
        and frame.encodes.ge(frame.abandoned).all()
        and frame[["encodes", "abandoned", "late", "stalls_ms", "wait_ms"]]
        .ge(0)
        .all()
        .all()
    ):
        raise ValueError("Unexpected retry or renderer")
    ids = ["mode", "front", "challenge", "codec_ms", "phase"]
    ctrl = frame[frame.lead == 1000].set_index(ids)
    groups = []
    for lead in leads:
        x = frame[frame.lead == lead].set_index(ids).loc[ctrl.index]
        index = ["mode", "challenge"]
        fields = [
            "wait_ms",
            "stalls_ms",
            "exposed_ms",
            "max_sent_ms",
            "evaluations",
            "late",
        ]
        delta = (x[fields] - ctrl[fields]).round(5)
        g = x.groupby(index)
        result = g.agg(
            n=("wait_ms", "size"),
            encodes=("encodes", "sum"),
            retries=("abandoned", "sum"),
            stalls=("stalls_ms", lambda v: v.gt(0).sum()),
            late=("late", "sum"),
        )
        result["packet_ms"] = packet
        result["lead"] = lead
        result["equal"] = delta.eq(0).all(axis=1).groupby(index).sum()
        result["later"] = delta.wait_ms.gt(0).groupby(index).sum()
        result["worst_wait"] = delta.wait_ms.groupby(index).max()
        result["max_growth"] = delta.stalls_ms.groupby(index).max()
        groups.append(result.reset_index())
    return pd.concat(groups, ignore_index=True)


def verify_grid(data):
    if set(data.packet_ms) != set(GRID):
        raise ValueError("Incomplete retry grid")
    for p, (leads, costs, profiles, challenges) in GRID.items():
        x = data[data.packet_ms == p]
        cohort(x, mode=("joint7", "paced7"), challenge=challenges, lead=leads)
        if not (
            x.n.eq(32 * len(costs) * len(profiles)).all()
            and x.equal.between(0, x.n).all()
            and x.retries.between(0, x.encodes).all()
            and x[x.lead == 1000].eval("equal==n").all()
        ):
            raise ValueError("Incorrect encoder counts")
    return (
        data.groupby(["packet_ms", "lead"])
        .agg(
            cases=("n", "sum"),
            encodes=("encodes", "sum"),
            retries=("retries", "sum"),
            equal=("equal", "sum"),
            later=("later", "sum"),
            worst_wait=("worst_wait", "max"),
            max_growth=("max_growth", "max"),
            late=("late", "sum"),
            stalls=("stalls", "sum"),
        )
        .reset_index()
    )


def ledger(record, base):
    """Separate duplicate work, GOP resets, and unrelated timeline changes."""
    w = record["wire_seams"]
    ref = base["wire_seams"]
    ticks = [p[0] for p in record["packets"]]
    attempts = Counter(tick for tick, _ in w["costs"])
    drops = [e for e in record["events"] if e["event"] == "encoded_discard"]
    if not (
        len(ticks) == w["packets"] == len(w["pixels"]) == len(record["video_digests"])
        and len(ticks) == len(set(ticks))
        and w["observed"] == sum(record["video_bytes"])
        and sum(attempts.values()) == w["attempts"]
        and all(attempts[t] for t in ticks)
        and all(t in ticks and attempts[t] > 1 for t in w["lost"])
        and len(w["lost"]) == len(w["plain_steps"]) == len(w["observed_steps"])
        and (
            w["lost"] or (w["reference"] == w["actual"] and w["observed"] == w["plain"])
        )
    ):
        raise ValueError("Missing encoder records")

    def clock(r):
        return [p[:3] + p[6:] for p in r["packets"]]

    same_timeline = clock(record) == clock(base)
    same_pixels = w["pixels"] == ref["pixels"]
    if same_pixels and w["reference"] != ref["reference"]:
        raise ValueError("Different clean encodes of the same input")
    repeat = sum(attempts[t] - 1 for t in ticks)
    # An extra attempt may be scheduled just before the measurement stops.
    # Count it independently of redundant work at a delivered position.
    current = record["mode"]
    if base["mode"] != REPLAY[current] or (
        base["name"],
        base["phase"],
        base["cut_ms"],
    ) != (record["name"], record["phase"], record["cut_ms"]):
        raise ValueError("Wrong paired control")
    return {
        "mode": current,
        "case": record["name"],
        "phase": record["phase"],
        "delivered": len(ticks),
        "attempts": w["attempts"],
        "repeat": repeat,
        "pending": w["attempts"] - len(ticks) - repeat,
        "discarded": len(drops),
        "idle_drops": sum(e["speech"] == 0 for e in drops),
        "resets": len(w["lost"]),
        "plain": w["plain"],
        "coded": w["observed"],
        "clean": w["actual"] == w["reference"],
        "same_timeline": same_timeline,
        "same_pixels": same_pixels,
        "same_wire": w["actual"] == ref["actual"],
        "codec_ms": sum(ms for _, ms in w["costs"]),
        "clean_luma": sum(w["plain_steps"]),
        "coded_luma": sum(w["observed_steps"]),
    }


def export(root):
    d = playback(root, ("retry",), ("retrycut",), control="source7")
    for job, group in (("retry", "turns"), ("retrycut", "cuts")):
        records = rows(root / job, "playback.jsonl", "turns")
        lookup = {(r["name"], r["phase"], r["mode"]): r for r in records}
        info = [
            ledger(r, lookup[r["name"], r["phase"], REPLAY[r["mode"]]]) for r in records
        ]
        table = d[group].rename(columns={"method": "mode"})
        d[group] = table.merge(pd.DataFrame(info), on=PACKET, validate="1:1")
    d["grid"] = pd.concat(
        [
            grid(pd.read_csv(root / f"encoder-{file}.csv"), p)
            for p, file in ((200, "grid"), (120, "new"))
        ]
    )
    return {"retry_" + name: table for name, table in d.items()}


def compare(turns, cuts, sound, movies):
    cohort(turns, case=SOURCES, phase=range(0, 32, 4), mode=REPLAY)
    cohort(cuts, case=["answer"], phase=CUTS, mode=REPLAY)
    for data, labels in ((movies, REPLAY), (sound, tuple(REPLAY)[1:])):
        cohort(data[data.job == "retry"], method=labels, name=SOURCES, phase=[16])
        cohort(data[data.job == "retrycut"], method=REPLAY, name=["answer"], phase=[16])
        if set(data.job) != {"retry", "retrycut"}:
            raise ValueError("Unexpected trial")
    if not cuts.cut.eq(cuts.phase.map(CUTS)).all():
        raise ValueError("Wrong interruption phase")
    for t in (turns, cuts):
        base = t["mode"].isin(("source7", "exact7"))
        if not (
            t.loc[base, ["same_timeline", "same_pixels", "same_wire"]].all().all()
            and t.attempts.eq(t.delivered + t.repeat + t.pending).all()
            and t.resets.between(0, t.repeat).all()
            and t.idle_drops.between(0, t.discarded).all()
            and t.loc[t.resets == 0, "clean"].all()
            and t.loc[t.clean, "coded"].eq(t.loc[t.clean, "plain"]).all()
            and np.isfinite(t[["clean_luma", "coded_luma", "codec_ms"]]).all().all()
        ):
            raise ValueError("Broken retry counters")
    by = turns.groupby("mode")
    x = by[
        [
            "delivered",
            "attempts",
            "repeat",
            "discarded",
            "idle_drops",
            "pending",
            "resets",
            "clean",
            "same_timeline",
            "same_pixels",
            "same_wire",
            "plain",
            "coded",
            "codec_ms",
            "clean_luma",
            "coded_luma",
        ]
    ].sum()
    for field in ("clean_luma", "coded_luma"):
        x[field] = x[field].div(x.resets.clip(lower=1))
    x["extra_bytes_pct"] = 100 * (x.coded / x.plain - 1)
    x["p95"] = by.delay.quantile(0.95)
    x["gaps"] = by.gaps.max()
    x["PCM"] = by.exact.sum()
    stop = cuts.groupby("mode")
    x["hold"] = stop.hold_ms.max()
    x["old"] = stop.old_motion.max()
    x["late"] = stop.late_speech_packets.sum()
    x["post"] = stop.sound_after_mute.sum()
    return x.reset_index()
