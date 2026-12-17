"""Verify read-only cache service, continuation, and paced handoff independently."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort, finished

from . import page_report, warm
from .natural import PORTRAITS

MODES = ("demand", "sealed")
REPLAY = {
    "prefix": "lookup",
    "labels": {"ahead7": "joint7", "sealed7": "joint7"},
    "modes": ("joint7", "ahead7", "sealed7"),
}
NAMES = (
    "lookups",
    "forks",
    "lookup_turns",
    "lookup_cuts",
    "lookup_sound",
    "lookup_movies",
    "lookup_signals",
)


def export(root):
    finished(root, "lookup", thermal=True)
    spec = json.loads((root / "lookup/protocol.json").read_text())
    if tuple(spec["arms"]) != MODES or spec["pairs"] != 5 or spec["repeats"] != 6:
        raise ValueError("Wrong sealing experiment")
    return {
        **{
            k: pd.DataFrame(rows(root / "lookup", k + ".jsonl"))
            for k in ("lookups", "forks")
        },
        **page_report.dispatch(root, pacing=REPLAY),
    }


def verify(d, x, turns, cuts, sound, movies, signals):
    cohort(
        d, key=PORTRAITS, method=MODES, repeat=range(6), tick=[0, 25, 57, 89, 121, 153]
    )
    cohort(x, key=PORTRAITS, method=MODES, tick=range(25, 186, 16))
    if not (
        x.exact.all()
        and x.copies.eq((x.tick - 25).mod(32).eq(16)).all()
        and x.rebuilds.eq(0).all()
        and x.decoded.eq(x.tick + 32).all()
        and x[["wire", "first", "next_ms", "lead_ms"]].gt(0).all().all()
        and d[["render_ms", "encode_ms", "seal"]].gt(0).all().all()
        and d.groupby("key").seal.nunique().eq(1).all()
        and x.groupby(["key", "tick"]).wire.nunique().eq(1).all()
    ):
        raise ValueError("Inconsistent copy or restore")
    work = (
        d.assign(total=d.render_ms + d.encode_ms)
        .groupby(["key", "repeat", "method"])
        .total.sum()
        .unstack()
    )
    work["ratio"] = work.demand / work.sealed
    roll = (
        x.assign(midpoint=x.copies.eq(1))
        .groupby(["midpoint", "method"])[["first", "next_ms"]]
        .median()
    )
    stats = warm.compare(turns, cuts, sound, movies, **REPLAY)
    for job, labels, phases in (
        ("lookupturn", warm.SOURCES, range(0, 32, 4)),
        ("lookupcut", ["answer"], warm.CUTS),
    ):
        cohort(
            signals[signals.job == job],
            mode=["ahead7", "sealed7"],
            case=labels,
            phase=phases,
        )
    requested = signals.predicted.ge(0)
    hits = requested & signals.actual.eq(signals.predicted)
    if not (
        len(signals) == 64
        and signals.hits.eq(hits).all()
        and signals.transfer.gt(0).eq(requested).all()
        and signals.copies.eq(
            requested.astype(int)
            + signals.actual.isin(range(41, 170, 32)).astype(int)
            - hits.astype(int)
        ).all()
        and np.isfinite(signals.select_dtypes("number")).all().all()
        and signals.ms.gt(0).all()
    ):
        raise ValueError("Invalid warm branch transfer accounting")
    alternatives = stats.set_index("method")
    normal = alternatives.loc["ahead7"]
    fast = alternatives.loc["sealed7"]
    first = x.groupby("method")["first"].median()
    current = turns.groupby("mode").render.median()
    checks = pd.DataFrame(
        [
            {
                "service_ratio": work.ratio.median(),
                "switch_ratio": first.sealed / first.demand,
                "render_ratio": current.sealed7 / current.ahead7,
                "sound_ratio": fast.p95 / normal.p95,
                "pass": (
                    work.ratio.median() >= 2
                    and fast.clean == 24
                    and fast.cuts == 8
                    and fast.p95 <= normal.p95 * 1.05
                    and first.sealed <= first.demand * 1.05
                    and current.sealed7 <= current.ahead7 * 1.05
                ),
            }
        ]
    )
    return work, roll, stats, checks


def _life(root, job):
    """Both arms use identical model and graphs, only the bank is extra."""
    finished(root, job, thermal=True)
    folder = root / job
    spec = json.loads((folder / "protocol.json").read_text())
    if (
        spec["arms"] != ["direct", "sealed"]
        or spec["repeats"] != 256
        or spec["pairs"] != 5
    ):
        raise ValueError("Wrong reuse protocol")
    cards = pd.DataFrame(rows(folder, "build.jsonl"))
    cohort(cards, key=PORTRAITS)
    data = pd.DataFrame(rows(folder, "life.jsonl")).merge(
        cards[["key", "setup", "peak"]],
        on=["key", "setup"],
        how="left",
        validate="many_to_one",
    )
    return data, cards


def lifetime(root):
    plain, a = _life(root, "lifetime")
    registered, b = _life(root, "registered")
    slabs, c = _life(root, "slabs")
    cards = pd.concat(
        [
            a.assign(job="lifetime"),
            b.assign(job="registered"),
            c[a.columns].assign(job="slabs"),
        ],
        ignore_index=True,
    )
    if not (
        cards.witness.str.fullmatch("[0-9a-f]{64}").all()
        and cards.groupby("key").witness.nunique().eq(1).all()
        and cards.witness.nunique() == 2
    ):
        raise ValueError("Unequal prefixes or restored states")
    return {
        "life": plain,
        "life_registered": registered,
        "life_slabs": slabs,
        "life_allocation": c[
            ["key", "mapping", "joined", "slabs", "reserved", "payload", "fields"]
        ],
        "life_build": cards.drop(columns="witness").assign(same=True),
    }


def repeat_costs(plain, registered, slabs, details, cards):
    cohort(cards, key=PORTRAITS, job=["lifetime", "registered", "slabs"])
    cohort(details, key=PORTRAITS)
    pool = details.merge(cards[cards.job.eq("slabs")], on="key", validate="one_to_one")
    if not (
        pool.mapping.gt(0).all()
        and pool.joined.ge(pool.mapping).all()
        and (pool.joined + 0.02 >= pool.prime).all()
        and (pool.joined + pool.move + pool.freeze <= pool.setup + 0.02).all()
        and pool.slabs.between(1, 48).all()
        and pool.reserved.eq(12 * 2**30).all()
        and pool.payload.between(1, pool.slabs * 2**28).all()
        and pool.fields.gt(0).all()
        and pool.fields.nunique() == 1
        and pool.payload.nunique() == 1
    ):
        raise ValueError("Unverified slab use or timing")
    if not (
        cards.same.eq(True).all()
        and cards.threaded.eq(cards.job.ne("lifetime")).all()
        and cards[["prime", "move", "freeze"]].gt(0).all().all()
        and (cards.setup + 0.02 >= cards.prime + cards.move + cards.freeze).all()
        and np.isfinite(cards.select_dtypes("number")).all().all()
    ):
        raise ValueError("Unverified allocator or time partition")
    ids = ["key", "repeat", "method"]
    cols = ["tick", "position", "wire", "calls"]
    results = []
    original = plain.set_index(ids)[cols].sort_index()
    for job, samples in (
        ("lifetime", plain),
        ("registered", registered),
        ("slabs", slabs),
    ):
        if not original.equals(samples.set_index(ids)[cols].sort_index()):
            raise ValueError("Unequal paired workload")
        stats = costs(samples)
        measured = cards[cards.job.eq(job)].set_index("key")
        if not (
            samples.setup.eq(samples.key.map(measured.setup)).all()
            and samples.peak.eq(samples.key.map(measured.peak)).all()
        ):
            raise ValueError("Inconsistent setup charge")
        results.append(stats.assign(job=job))
    return pd.concat(results, ignore_index=True)


def costs(data):
    """Return a measured prefix cost curve, including one construction per key."""
    cohort(data, key=PORTRAITS, repeat=range(256), method=["direct", "sealed"])
    keys = ["key", "repeat"]
    if not (
        data.exact.eq(True).all()
        and np.isfinite(data.select_dtypes("number")).all().all()
        and data[["setup", "wall", "audit", "wire", "peak"]].gt(0).all().all()
        and data[["render", "encode"]].ge(0).all().all()
        and (data.wall + 0.02 >= data.render + data.encode).all()
        and data.calls.eq(1 + (data.tick - 25 + 31) // 32).all()
        and data.groupby("key")[["setup", "peak"]].nunique().eq(1).all().all()
        and data.groupby(keys)[["tick", "wire"]].nunique().eq(1).all().all()
        and data.position.isin([0, 1]).all()
        and data.groupby(keys).position.sum().eq(1).all()
    ):
        raise ValueError("Missing or unmatched service")
    samples = sorted([*range(25, 153, 16), *([153] * 4), *([169] * 3), *([185] * 17)])
    for _, batch in data.groupby(["key", "method", data.repeat // 32]):
        if sorted(batch.tick) != samples or batch.position.sum() != 16:
            raise ValueError("Unbalanced order or wrong prefix mix")
    result = []
    for key, part in data.groupby("key"):
        d = part.pivot(
            index="repeat", columns="method", values=["wall", "audit"]
        ).sort_index()
        setup = part.setup.iloc[0]
        work = d.wall.cumsum()
        audited = work + d.audit.cumsum()
        ratio = work.direct / (work.sealed + setup)
        for count in [1, 2, 4, 8, 16, 32, 64, 100, 128, 192, 256]:
            i = count - 1
            result.append(
                {
                    "key": key,
                    "uses": count,
                    "build": setup,
                    "direct_s": work.direct[i] / 1000,
                    "cached_s": (work.sealed[i] + setup) / 1000,
                    "ratio": ratio[i],
                    "with_audit": audited.direct[i] / (audited.sealed[i] + setup),
                    "every_call": work.direct[i] / (work.sealed[i] + setup * count),
                    "warm": work.direct[i] / work.sealed[i],
                    "peak_gib": part.peak.iloc[0] / 2**30,
                }
            )
    return pd.DataFrame(result)


def reuse_sensitivity(samples):
    """Keep the build, remove one entire balanced group at a time."""
    costs(samples)
    observed = []
    for key, part in samples.groupby("key"):
        init = part.setup.iloc[0]
        work = part.pivot(index="repeat", columns="method", values="wall").sort_index()
        order = work.cumsum()
        speed = order.direct / (init + order.sealed)
        groups = work.groupby(work.index // 32).sum()
        rest = work.sum() - groups
        ratio = rest.direct / (init + rest.sealed)
        failure = speed[speed < 100].index
        first = int(failure.max() + 2) if len(failure) else 1

        # Eight of every 32 are the earlier cuts, exactly one of each length.
        subsets = part.groupby([part.tick.lt(153), "method"]).wall.sum().unstack()
        subset = subsets.direct / (init + subsets.sealed)

        observed.append(
            {
                "key": key,
                "low224": ratio.min(),
                "high224": ratio.max(),
                "only64": subset.at[True],
                "only192": subset.at[False],
                "stable100x": first if first <= len(work) else None,
                "hits_per_arm": len(work),
            }
        )
    return pd.DataFrame(observed)


BOUNCE = ("pinned", "ordinary", "bounded")


def buffers(root):
    job = "bounce"
    finished(root, job, thermal=True)
    config = json.loads((root / job / "protocol.json").read_text())
    if config["arms"] != list(BOUNCE) or config["repeats"] != 3:
        raise ValueError("Unexpected checkpoint staging experiment")
    return {
        "staging_memory": pd.DataFrame(rows(root / job, "storage.jsonl")),
        "staging_times": pd.DataFrame(rows(root / job, "restores.jsonl")).rename(
            columns={"path": "variant"}
        ),
    }


def staged(memory, events):
    cohort(memory, key=PORTRAITS)
    ids = ["key", "tick"]
    cohort(
        events, key=PORTRAITS, tick=range(41, 170, 32), variant=BOUNCE, turn=range(3)
    )
    allowed = events.variant.eq("bounded")
    if not (
        memory.actual_pinned.eq(True).all()
        and memory.fully.eq(12 << 30).all()
        and memory.locked.eq(96 << 20).all()
        and memory["size"].eq(memory.locked).all()
        and memory.fields.eq(5020).all()
        and memory.payload.eq(12556959744).all()
        and memory.backing.ge(memory.payload).all()
        and memory[["prime", "ordinary", "pinned", "alloc"]].gt(0).all().all()
        and events.method.eq("sealed").all()
        and events.exact.eq(True).all()
        and events.rebuilds.eq(0).all()
        and events.decoded.eq(events.tick + 32).all()
        and events["rank"].isin(range(3)).all()
        and events.groupby([*ids, "turn"])["rank"].nunique().eq(3).all()
        and events.groupby([*ids, "variant"])["rank"].nunique().eq(3).all()
        and events.groupby(ids).wire.nunique().eq(1).all()
        and events[["stage", "first", "next_ms", "wire", "lead_ms"]].gt(0).all().all()
        and events.loc[~allowed, ["moved", "blocks"]].eq(0).all().all()
        and events.loc[allowed, "blocks"].gt(0).all()
        and events.loc[allowed, "moved"].gt(0).all()
        and (events.moved <= events.blocks * (48 << 20)).all()
        and events.loc[allowed]
        .groupby(ids)[["moved", "blocks"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        and all(
            np.isfinite(s.select_dtypes("number")).all().all() for s in (memory, events)
        )
    ):
        raise ValueError("Unverified transfer, continuation or allocation")
    cost = events.assign(total=events.stage + events["first"])
    result = cost.groupby("variant").agg(
        count=("turn", "size"),
        median=("stage", "median"),
        stage95=("stage", lambda x: x.quantile(0.95)),
        maximum=("stage", "max"),
        over=("stage", lambda x: x.gt(120).sum()),
        render=("first", "median"),
        render95=("first", lambda x: x.quantile(0.95)),
        combined=("total", "median"),
        late=("total", lambda x: x.gt(640).sum()),
    )
    result["passes"] = (
        result.over.eq(0)
        & result.late.le(result.at["pinned", "late"])
        & result.render95.le(result.at["pinned", "render95"] * 1.05)
    )
    return result


STAGING = {
    "prefix": "stage",
    "labels": {"pinned7": "joint7", "bounded7": "joint7"},
    "modes": ("joint7", "pinned7", "bounded7"),
}


TRIALS = ("stage", "scan", "safe")


def paced_export(root, prefix="stage"):
    if prefix not in TRIALS:
        raise ValueError("Unknown scan policy")
    tables = page_report.dispatch(root, pacing={**STAGING, "prefix": prefix})
    events = []
    scans = []
    for job in (prefix + "turn", prefix + "cut"):
        meta = json.loads((root / job / "offload.json").read_text())
        if not (
            meta["pinned"]
            and meta["locked"] == 96 << 20
            and meta["payload"] == 12556959744
            and min(meta["pinned_ms"], meta["ordinary_ms"]) > 0
        ):
            raise ValueError("Changed staging size or host tier")
        for item in rows(root / job, "playback.jsonl", "turns"):
            if prefix != "stage":
                policy = item["heap"]
                if not item["cycle_freed"] or not policy["automatic"]:
                    raise ValueError("Collection suppressed or sentinel alive")
                if item.get("cut_error_ms", 0) < 0:
                    raise ValueError(
                        "Scheduled tail needs signed dispatch, not absolute error"
                    )
                scans.append(
                    {
                        "job": job,
                        "case": item["name"],
                        "mode": item["mode"],
                        "phase": item["phase"],
                        "forced": item["forced_ms"],
                        "lateness": item["start_late_ms"],
                        "objects": policy["objects"],
                        "cleanup": policy["collect_ms"],
                        "freeze": policy["freeze_ms"],
                    }
                )
            copies = [e for e in item["events"] if e["event"] == "stage_bytes"]
            if item["mode"] == "joint7":
                if copies:
                    raise ValueError("Unexpected reference transfer")
                continue
            (event,) = copies
            events.append(
                {
                    "job": job,
                    "case": item["name"],
                    "mode": item["mode"],
                    "phase": item["phase"],
                    "moved": event["moved"],
                    "bounded": event["bounded"],
                }
            )
    if scans:
        tables[prefix + "_scans"] = pd.DataFrame(scans)
    name = prefix + "_signals"
    keys = ["case", "phase", "mode", "job"]
    checked = tables[name].merge(
        pd.DataFrame(events), on=keys, validate="1:1", how="outer"
    )
    if checked.isna().any().any():
        raise ValueError("Missing first speech staging event")
    tables[name] = checked
    return tables


def paced_check(turns, cuts, sound, movies, signals, prefix="stage"):
    report = warm.compare(turns, cuts, sound, movies, **{**STAGING, "prefix": prefix})
    for job, sources, phases in [
        (prefix + "turn", warm.SOURCES, range(0, 32, 4)),
        (prefix + "cut", ["answer"], warm.CUTS),
    ]:
        cohort(
            signals[signals.job == job],
            mode=STAGING["labels"],
            case=sources,
            phase=phases,
        )
    requested = signals.predicted.ge(0)
    hits = requested & signals.actual.eq(signals.predicted)
    if not (
        len(signals) == 64
        and signals.hits.eq(hits).all()
        and signals.transfer.gt(0).eq(requested).all()
        and signals.copies.eq(
            requested.astype(int)
            + signals.actual.isin(range(41, 170, 32)).astype(int)
            - hits.astype(int)
        ).all()
        and signals.bounded.eq(signals["mode"].eq("bounded7")).all()
        and signals.moved.ge(0).all()
        and signals.moved.gt(0).eq(signals.bounded & signals.copies.gt(0)).all()
        and np.isfinite(signals.select_dtypes("number")).all().all()
        and signals.ms.gt(0).all()
    ):
        raise ValueError("Unaccounted staging copy or hit")
    copies = (
        signals[requested]
        .assign(missed=lambda x: x.lead.lt(0))
        .groupby(["job", "mode"])
        .agg(
            requested=("predicted", "size"),
            hits=("hits", "sum"),
            behind=("missed", "sum"),
            p95=("transfer", lambda x: x.quantile(0.95)),
            slowest=("transfer", "max"),
            minimum_lead=("lead", "min"),
        )
    )
    table = report.set_index("method")
    limited, ref = table.loc["bounded7"], table.loc["pinned7"]
    same, small = [
        turns[turns["mode"] == mode].set_index(["case", "phase"]).sort_index()
        for mode in ("pinned7", "bounded7")
    ]
    delta = same.delay - small.delay
    verdict = pd.DataFrame(
        [
            {
                "earlier": int(delta.gt(0.05).sum()),
                "later": int(delta.lt(-0.05).sum()),
                "largest_delay": -delta.min(),
                "max_hold_change": limited.hold - ref.hold,
                "first_ratio": limited.video / ref.video,
                "passed": limited.clean == ref.clean == 24
                and limited.cuts == ref.cuts == 8
                and limited.p50 <= ref.p50 * 1.05
                and limited.p95 <= ref.p95 * 1.05,
            }
        ]
    )
    return report, copies, verdict


def compare_scans(load):
    """Pair each forced pause by source, phase, mode and cut status."""
    cohorts = []
    keys = ["case", "mode", "phase", "cut_job"]
    for prefix in ("scan", "safe"):
        turns, cuts = load(prefix + "_turns"), load(prefix + "_cuts")
        d = load(prefix + "_scans").copy()
        if set(d.job) != {prefix + "turn", prefix + "cut"} or len(d) != 96:
            raise ValueError("Wrong number of probes")
        d["cut_job"] = d.job.str.endswith("cut")
        x = pd.concat(
            [
                turns[["case", "mode", "phase", "gaps", "late"]].assign(
                    cut_job=False, cut_error=0, old_motion=0, after=0
                ),
                cuts[
                    [
                        "case",
                        "mode",
                        "phase",
                        "gap",
                        "cut_error",
                        "old_motion",
                        "late_speech_packets",
                        "sound_after_mute",
                    ]
                ]
                .rename(
                    columns={
                        "gap": "gaps",
                        "late_speech_packets": "late",
                        "sound_after_mute": "after",
                    }
                )
                .assign(cut_job=True),
            ]
        )
        y = d.merge(x, on=keys, how="outer", validate="one_to_one")
        if not (
            len(y) == 96
            and not y.isna().any().any()
            and y.objects.gt(0).eq(prefix == "safe").all()
            and np.isfinite(y.select_dtypes("number")).all().all()
            and y.forced.gt(0).all()
            and y.cleanup.gt(0).all()
            and y[["freeze", "objects", "gaps", "late", "after", "old_motion"]]
            .ge(0)
            .all()
            .all()
        ):
            raise ValueError("Mismatched full scan")
        cohorts.append(y.set_index(keys).sort_index())
    a, b = cohorts
    if not a.index.equals(b.index):
        raise ValueError("Unpaired comparisons")
    result = []
    for mode in STAGING["modes"]:
        u, v = [g.xs(mode, level="mode") for g in (a, b)]
        cut = u.index.get_level_values("cut_job")
        gain = (1 - v.forced / u.forced).median()
        before, after = [g[cut].cut_error.abs().quantile(0.95) for g in (u, v)]
        motion_delta = (v[cut].old_motion - u[cut].old_motion).max()
        new_gaps = ((v.gaps > 0) & (u.gaps <= 0)).sum()
        added_audio = ((v.late > u.late) | (v.after > u.after)).sum()
        result.append(
            {
                "method": mode,
                "runs": len(v),
                "scan": u.forced.median(),
                "safe": v.forced.median(),
                "paired_reduction": gain,
                "safe_prep": (v.cleanup + v.freeze).median(),
                "error95": before,
                "safe95": after,
                "new_gaps": new_gaps,
                "additional_audio": added_audio,
                "extra_motion": motion_delta,
                # The historical gate starts when the callback fires. Rebase
                # to the scheduled cut as well. A frozen loop can otherwise
                # appear to leave less stale motion after a barge-in.
                "scheduled_change": (
                    v[cut].old_motion
                    + v[cut].cut_error
                    - u[cut].old_motion
                    - u[cut].cut_error
                ).max(),
                "earlier_end": (
                    (v[cut].old_motion + v[cut].cut_error)
                    < (u[cut].old_motion + u[cut].cut_error) - 40
                ).sum(),
                "passed": gain >= 0.90
                and after < before
                and not new_gaps
                and not added_audio
                and motion_delta <= 40,
            }
        )
    return pd.DataFrame(result).set_index("method")
