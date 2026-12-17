"""Falsification tests for moving the packet origin during a silent turn."""

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished
from phase3.records.playout import playback

from . import decisions, waiting

MODES = ("joint7", "shiftD")
JOBS = ("clockturn", "clockother")
STOP = "clockcut"
OLD = ("joint7", "shiftA", "shiftB", "shiftC")
NEW = (*MODES, "shiftE", "shiftF")
KEY = ["case", "phase"]
SCREENS = {"head": 0.05, "torso": 0.05, "change": 0.10, "flash": 0.05}
PRESERVE = ["head_motion", "torso_motion", "speech_range"]


def simulation(root):
    summaries = []
    for stem, methods in (("clock", OLD), ("safeshift", NEW)):
        for i in range(3 + int(methods == NEW)):
            d = pd.read_csv(root / f"{stem}{i}.csv")
            modes = MODES if i == 3 else methods
            if i == 0:
                axes = {
                    "case": waiting.SOURCES,
                    "phase": range(32),
                    "speed": decisions.PROFILES,
                    "mode": modes,
                }
                cohort(
                    d.assign(speed=list(zip(d.front, d.suffix, strict=True))), **axes
                )
                k = list(decisions.PLACEMENTS)
            elif i == 3:
                cohort(
                    d.assign(speed=list(zip(d.front, d.suffix, strict=True))),
                    phase=range(1, 32, 4),
                    speed=((0.290, 0.2), (0.33, 0.205), (0.40, 0.28), (0.455, 0.299)),
                    transport=(0.015, 0.07, 0.11),
                    packet_ms=(40, 160, 260),
                    challenge=(
                        "normal",
                        "gpu",
                        "provider",
                        "receipt",
                        "later4",
                        "combined120",
                    ),
                    mode=modes,
                )
            else:
                waiting.simulation(d, 3 if i == 1 else 4, modes)
            if i:
                k = ["phase", "front", "suffix", "packet_ms", "challenge", "transport"]
            ref = d[d["mode"].eq("joint7")]
            if not (
                d.padded.eq(0).all()
                and ref.admitted.eq(0).all()
                and d.admitted.isin([0, 1]).all()
                and np.isfinite(d[["late", "stalls_ms", "wait_ms", "exposed_ms"]])
                .all()
                .all()
            ):
                raise ValueError("Invalid origin sweep")
            fields = ["wait_ms", "late", "stalls_ms", "exposed_ms"]
            g = d.merge(ref[k + fields], on=k, suffixes=("", "_ctrl"), validate="m:1")
            gain = g.wait_ms_ctrl - g.wait_ms
            x = g.assign(
                gain=gain,
                earlier=gain.gt(0.05),
                slower=gain.lt(-0.05),
                new_late=g.late.gt(g.late_ctrl),
                stall=g.stalls_ms.gt(g.stalls_ms_ctrl + 0.05),
                risk=g.exposed_ms.gt(g.exposed_ms_ctrl + 0.05),
            )
            y = x.groupby("mode").agg(
                n=("phase", "size"),
                edits=("admitted", "sum"),
                early=("earlier", "sum"),
                delayed=("slower", "sum"),
                late=("new_late", "sum"),
                risk=("risk", "sum"),
                longer=("stall", "sum"),
                minimum=("gain", "min"),
                gain=("gain", "mean"),
                maximum=("gain", "max"),
                p95=("wait_ms", lambda a: a.quantile(0.95)),
            )
            summaries.append(y.reset_index().assign(grid=i, job=stem))
    return pd.concat(summaries)


def verify_grids(data):
    for grid, n in enumerate((288, 768, 1728, 1728)):
        for stem, modes in (("clock", OLD), ("safeshift", NEW)):
            part = data[data.grid.eq(grid) & data.job.eq(stem)]
            if grid == 3 and stem == "clock":
                continue
            cohort(part, mode=MODES if grid == 3 else modes, n=[n])
    scores = data.drop(columns=["job", "mode"])
    if not (
        len(scores) == 26
        and np.isfinite(scores).all().all()
        and scores.drop(columns=["minimum", "maximum", "gain"]).ge(0).all().all()
        and (scores.edits <= scores.n).all()
        and (scores.early + scores.delayed <= scores.n).all()
        and (scores.minimum <= scores.gain + 1e-6).all()
        and (scores.gain <= scores.maximum + 1e-6).all()
        and data.loc[
            data["mode"].eq("joint7"),
            [
                "edits",
                "early",
                "delayed",
                "late",
                "risk",
                "longer",
                "minimum",
                "gain",
                "maximum",
            ],
        ]
        .eq(0)
        .all()
        .all()
    ):
        raise ValueError("Incomplete grid totals")


def forks(root):
    count = finished(root, "clockguard", thermal=True)
    if count["eager"] != 32 or count["replays"] < 16 * 16:
        raise ValueError("Unexpected warm dispatch")
    raw = pd.DataFrame(rows(root / "clockguard", "forks.jsonl", "rows"))
    if not (
        raw.groupby("recording").source.nunique().eq(1).all()
        and raw.groupby(["key", "tick"]).commit.nunique().eq(1).all()
    ):
        raise ValueError("Different input within a matched cell")
    for k in ("first", "second", "base", "base_again"):
        raw[[k, k + "_next"]] = np.stack(raw.pop(k))
    return raw.drop(columns=["source", "speech", "previous", "commit"])


def check_forks(x):
    cohort(
        x,
        key=["call02", "call07"],
        recording=[f"case-{i}-call07" for i in range(1, 5)],
        tick=[8, 24],
    )
    if not (
        x.verified.eq(True).all()
        and x[["first", "second", "base", "base_again", "change", "prior"]]
        .gt(0)
        .all()
        .all()
        and x.filter(regex="_next$").gt(0).all().all()
        and np.isfinite(x.drop(columns=["key", "recording"])).all().all()
    ):
        raise ValueError("Incomplete restore evidence")


def paired(root, modes, jobs, stop, *, dispatch=waiting.sent_speech):
    result = playback(root, jobs, (stop,), control="joint7")
    result["source"] = pd.concat(
        [
            waiting.source_control(root, job, modes, 2 * i, dispatch=dispatch)
            for i, job in enumerate(jobs)
        ]
    )
    result["cut_source"] = waiting.source_control(root, stop, modes, dispatch=dispatch)
    return result


def export(root):
    d = paired(root, MODES, JOBS, STOP)
    views = pd.DataFrame(
        [r for job in JOBS for r in rows(root / (job + "-view"), "onset.jsonl", "rows")]
    )
    return {
        **{"shift_" + k: v for k, v in d.items()},
        "idle_edges": forks(root),
        "origin_sweep": simulation(root),
        "origin_idr": pd.DataFrame(rows(root / "videostart", "events.jsonl", "rows")),
        "origin_motion": views.rename(columns={"name": "case"}),
    }


def quality(turns, views, *, modes=MODES, phases=range(0, 32, 2)):
    cohort(views, case=waiting.SOURCES, phase=phases, mode=modes)
    col = waiting.PACKET
    t = turns[col + ["first_tick"]].merge(views, on=col, validate="1:1")
    if not (
        len(t) == len(views)
        and t.first_tick.eq(t.tick).all()
        and t.span.isin([1, 2]).all()
        and t.frames.isin([30, 31]).all()
        and np.isfinite(t.drop(columns=["case", "mode"])).all().all()
        and t[[*SCREENS, *PRESERVE, "rest", "peak", "speech"]].ge(0).all().all()
        and t.peak.ge(t.speech).all()
    ):
        raise ValueError("Unmatched onset windows")
    a, b = (t[t["mode"] == m].set_index(KEY).sort_index() for m in modes)
    changed = b.tick.ne(a.tick)
    outputs = []
    for name, idx in (
        ("all", a.index),
        ("different", a[changed].index),
        ("tied", a[~changed].index),
    ):
        if not len(idx):
            continue
        for k in [*SCREENS, *PRESERVE, "rest", "speech", "peak"]:
            levels = (0.5, 0.95) if k in SCREENS else (0.5,)
            for p in levels:
                x, y = a.loc[idx, k], b.loc[idx, k]
                c, m = x.quantile(p), y.quantile(p)
                keep = True
                if k in SCREENS:
                    keep = m <= 1.10 * c + SCREENS[k]
                elif k in PRESERVE:
                    keep = m >= 0.90 * c
                outputs.append(
                    {
                        "panel": name,
                        "n": len(idx),
                        "metric": k,
                        "q": p,
                        "control": c,
                        "shifted": m,
                        "worst": (y - x).max(),
                        "passed": keep,
                    }
                )
    return pd.DataFrame(outputs)


def audit(load, assess):
    sweep = load("origin_sweep")
    verify_grids(sweep)
    print(sweep[sweep["mode"].isin(["shiftA", "shiftD"])].round(2))
    check_forks(load("idle_edges"))
    group = [
        load("shift_" + k)
        for k in ("turns", "cuts", "sound", "movies", "source", "cut_source")
    ]
    assess(*group, modes=MODES, jobs=JOBS, stop_job=STOP)
    print(check_coding(load("origin_motion"), load("origin_idr")).round(3))
    q = quality(group[0], load("origin_motion"))
    print(q.round(4).to_string(index=False))
    return q


CARRY = ("carryturn", "carryother")
CANCEL = "carrycut"


def carried(root):
    d = paired(root, MODES, CARRY, CANCEL)
    views = pd.DataFrame(
        [
            r
            for job in CARRY
            for r in rows(root / (job + "-view"), "onset.jsonl", "rows")
        ]
    )
    stream = []
    for job in CARRY:
        for r in rows(root / job, "playback.jsonl", "turns"):
            e = dict(r["wire_seams"])
            if (
                len(e.pop("rgb")) != 64
                or e["actual"] != sum(r["video_bytes"])
                or e["packets"] != len(r["packets"])
            ):
                raise ValueError("Different video was scored")
            stream.append(
                {"case": r["name"], "phase": r["phase"], "mode": r["mode"], **e}
            )
    return {
        **{"chain_" + k: v for k, v in d.items()},
        "chain_motion": views.rename(columns={"name": "case"}),
        "chain_join": pd.DataFrame(stream),
    }


def check_coding(views, events):
    cohort(events, case=waiting.SOURCES, phase=range(0, 32, 2), mode=MODES)
    g = views.merge(events, on=[*waiting.PACKET, "tick"], validate="1:1")
    if not (
        len(g) == len(views) == len(events)
        and g.prior.isin([8, 16]).all()
        and g.loc[g.prior.eq(8), "reset"].all()
        and g["mode"][g.prior.eq(8)].eq("shiftD").all()
    ):
        raise ValueError("Lost packet or unknown reset")
    return g.groupby(["mode", "prior", "reset"]).change.agg(
        ["min", "median", "max", "size"]
    )


def chain_audit(load, assess):
    x = load("chain_join")
    cohort(x, case=waiting.SOURCES, phase=range(0, 32, 2), mode=MODES)
    d = [
        load("chain_" + k)
        for k in ("turns", "cuts", "sound", "movies", "source", "cut_source")
    ]
    assess(*d, modes=MODES, jobs=CARRY, stop_job=CANCEL)
    scores = quality(d[0], load("chain_motion"))
    print(scores.round(4).to_string(index=False))
    r = x.merge(
        d[0][[*waiting.PACKET, "first_tick", "video_bytes"]],
        on=waiting.PACKET,
        validate="1:1",
    )
    if not (
        len(r) == len(x)
        and r.tracked.eq(r["mode"].eq(MODES[1])).all()
        and r.tick.eq(r.first_tick).all()
        # The turn ledger stops at the last spoken picture. The bitstream
        # check includes any trailing idle padding as well.
        and r.actual.ge(r.video_bytes).all()
        and r.actual.eq(r.new_bytes.where(r.tracked, r.old_bytes)).all()
        and r.attempts.ge(r.packets).all()
        and r.packets.gt(0).all()
        and r.independent[r.split].all()
        and r.tracked[r.split].all()
        and r.split.any()
        and np.isfinite(r.drop(columns=["case", "mode"])).all().all()
        and r.filter(regex="^rgb_|^original_|^carry_").ge(0).all().all()
    ):
        raise ValueError("Counterfactual encoder output misaligned")
    targets = [
        "independent",
        "continued",
        "rgb_join",
        "original_join",
        "carry_join",
        "original_mean",
        "carry_mean",
        "original_worst",
        "carry_worst",
        "original_flash",
        "carry_flash",
        "old_bytes",
        "new_bytes",
    ]
    print(
        r[r.split][targets]
        .astype(float)
        .agg(["median", "max", "sum"])
        .round(3)
        .to_string()
    )
    return scores


# Counterfactual cost of keeping a response to a possible barge-in.
ARMED = (*MODES, "reserveD")
TURN = "reserveturn"
MUTE = "backupcut"


def reserve(root):
    d = paired(root, ARMED, (TURN,), MUTE)
    views = pd.DataFrame(rows(root / (TURN + "-view"), "onset.jsonl", "rows"))
    waits = []
    for job in (TURN, MUTE):
        for r in rows(root / job, "playback.jsonl", "turns"):
            e = r["wire_seams"]
            if not (
                e["tracked"] == (r["mode"] != "joint7")
                and e["packets"] == len(r["packets"])
                and e["actual"] == sum(r["video_bytes"])
                and e["actual"] == e["new_bytes" if e["tracked"] else "old_bytes"]
                and len(e["rgb"]) == 64
                and ("recovery" in e) == (job == MUTE)
            ):
                raise ValueError("Missing or unmatched recovery evidence")
            if job == MUTE:
                trial = e["recovery"]
                packet = next(p for p in r["packets"] if p[0] == trial["tick"])
                if packet[2] or abs(packet[5] - trial["compute"]) > 0.1:
                    raise ValueError("Expected the timed recovery packet")
                waits.append(dict(phase=r["phase"], method=r["mode"], **trial))
    return {
        **{"backup_" + k: v for k, v in d.items()},
        "backup_motion": views.rename(columns={"name": "case"}),
        "backup_wait": pd.DataFrame(waits),
    }


def recovery_delays(waits, cuts):
    """Separate the time before issuing, generating, encoding and handing off."""
    cohort(waits, phase=[16, 0, 24, 8, 20, 26, 30, 14], method=ARMED)
    x = cuts.merge(waits, on=["phase", "method"], validate="1:1")
    if not (
        len(x) == len(waits) == len(cuts)
        and np.isfinite(waits.drop(columns="method")).all().all()
        and x.tick.gt(0).all()
        and x[["codec", "compute"]].gt(0).all().all()
        and x.encoded.ge(x.requested + x.compute + x.codec - 0.5).all()
        and x.entered.ge(x.encoded).all()
        and x.received.ge(x.entered).all()
        and x.used.le(x.prepared).all()
        and x.loc[x.method.ne("reserveD"), "prepared"].eq(0).all()
        and x.loc[x.used.gt(0), "requested"].lt(0).all()
    ):
        raise ValueError("Recovery timestamps or branch counters disagree")
    return x.assign(
        # Some computation precedes the cut. Do not count it twice.
        ready=x.requested + x.compute,
        slack=x.old_motion - x.received,
    )


def reserve_audit(load, assess):
    tables = [
        load("backup_" + k)
        for k in ("turns", "cuts", "sound", "movies", "source", "cut_source")
    ]
    assess(*tables, modes=ARMED, jobs=(TURN,), stop_job=MUTE)
    turns, cuts = tables[:2]
    t = recovery_delays(load("backup_wait"), cuts)
    views = load("backup_motion")
    cohort(views, case=waiting.SOURCES, phase=range(0, 32, 4), mode=ARMED)
    for mode in ARMED[1:]:
        pair = (ARMED[0], mode)
        scores = quality(
            turns[turns["mode"].isin(pair)],
            views[views["mode"].isin(pair)],
            modes=pair,
            phases=range(0, 32, 4),
        )
        print(mode, "onset failures", int((~scores.passed).sum()))
    print(
        t.groupby("method")[
            ["gap", "idle", "old_motion", "codec", "compute", "received"]
        ]
        .max()
        .round(2)
    )
    print(t.groupby("method")[["prepared", "used"]].sum())
    return t
