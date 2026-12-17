"""Queue evidence. Keep the replay clock, simulated clock and phone distinct."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort
from phase3.records.playout import sent_speech

MODES = ("joint7", "paced7", "pacedb7")
SOURCES = ("math", "answer", "search")
PACKET = ["case", "phase", "mode"]
STAGES = ["voice", "context", "slot", "render", "overhead", "hold", "queue", "leading"]
GRIDS = {
    1: ("joint7", "bound7", "meet7", "spare7"),
    2: ("joint7", "floor7", "floorb7", "floorc7"),
    3: (*MODES, "pacedc7"),
    4: (*MODES, "pacedc7"),
}


def simulation(frame, index, modes=None):
    confirm = index == 4
    challenges = (
        (
            "normal",
            "receipt",
            "provider",
            "gpu",
            "wire80",
            "wire120",
            "combined120",
            "later4",
            "later5",
        )
        if confirm
        else ("normal", "provider", "gpu", "combined40", "combined80", "later3")
    )
    sizes = (20, 120, 240) if confirm else (100, 200)
    speeds = (
        ((0.356, 0.230), (0.415, 0.270)) if confirm else ((0.37, 0.24), (0.43, 0.30))
    )
    d = frame.assign(speed=list(zip(frame.front, frame.suffix, strict=True)))
    cohort(
        d,
        phase=range(32),
        challenge=challenges,
        mode=GRIDS[index] if modes is None else modes,
        packet_ms=sizes,
        speed=speeds,
    )
    if not (
        d.transport.eq(0.04).all()
        and d.deadline_guard.eq(0).all()
        and d.active_reserve.eq(0.30).all()
        and d.replace_reserve.eq(0.14).all()
        and d.continuation_lead.eq(4).all()
        and d.padded.between(0, 8).all()
        and d.admitted.ge(0).all()
        and d.padded[d.admitted.eq(0)].eq(0).all()
        and d.admitted[d["mode"].eq("joint7")].eq(0).all()
        and np.isfinite(d[["wait_ms", "stalls_ms", "late", "evaluations"]]).all().all()
        and (d[["wait_ms", "stalls_ms", "late", "evaluations"]] >= 0).all().all()
    ):
        raise ValueError("Unexpected simulated conditions")
    k = ["phase", "challenge", "packet_ms", "speed"]
    ref = d[d["mode"].eq("joint7")][k + ["wait_ms", "stalls_ms"]]
    g = d.merge(ref, on=k, validate="many_to_one", suffixes=("", "_ctrl"))
    return (
        g.assign(
            grid=index,
            gain=g.wait_ms_ctrl - g.wait_ms,
            earlier=g.wait_ms < g.wait_ms_ctrl - 0.05,
            later=g.wait_ms > g.wait_ms_ctrl + 0.05,
            started=g.padded > 0,
            stalled=g.stalls_ms > 0.05,
            added=(g.stalls_ms > 0.05) & (g.stalls_ms_ctrl <= 0.05),
            worse=g.stalls_ms > g.stalls_ms_ctrl + 0.05,
        )
        .groupby(["grid", "challenge", "mode"])
        .agg(
            n=("phase", "size"),
            mean_gain=("gain", "mean"),
            median_gain=("gain", "median"),
            p95=("wait_ms", lambda v: v.quantile(0.95)),
            earlier=("earlier", "sum"),
            later=("later", "sum"),
            padded=("started", "sum"),
            stalls=("stalled", "sum"),
            new=("added", "sum"),
            longer=("worse", "sum"),
            worst=("stalls_ms", "max"),
            late=("late", "sum"),
            calls=("evaluations", "mean"),
        )
        .reset_index()
    )


def verify_simulation(s, grids=GRIDS):
    for i, arms in grids.items():
        group = s[s.grid.eq(i)]
        names = (
            [
                "normal",
                "receipt",
                "provider",
                "gpu",
                "wire80",
                "wire120",
                "combined120",
                "later4",
                "later5",
            ]
            if i == 4
            else ["normal", "provider", "gpu", "combined40", "combined80", "later3"]
        )
        cohort(group, challenge=names, mode=arms)
        if not group.n.eq(192 if i == 4 else 128).all():
            raise ValueError("Wrong challenge size")
    numeric = s.drop(columns=["challenge", "mode"])
    if not (
        set(s.grid) == set(grids)
        and np.isfinite(numeric).all().all()
        and (numeric.drop(columns=["mean_gain", "median_gain"]) >= 0).all().all()
        and (s.earlier + s.later <= s.n).all()
        and (s.padded <= s.n).all()
        and (s.stalls <= s.n).all()
        and (s.new <= s.longer).all()
        and (s.longer <= s.stalls).all()
        and s.loc[
            s["mode"] == "joint7",
            ["mean_gain", "median_gain", "earlier", "later", "padded", "new", "longer"],
        ]
        .eq(0)
        .all()
        .all()
    ):
        raise ValueError("Invalid paired challenge totals")


def check_origin(row):
    """Prove a shifted onset has an issued idle half and no shorter speech packets."""
    shifted = row["mode"] in ("shiftD", "reserveD")
    first = next(p[0] for p in row["packets"] if p[2])
    changed = (first - 25) % 16 != 0
    edits = [e for e in row["events"] if e["event"] == "divide_idle"]
    if len(edits) > int(shifted):
        raise ValueError("Unexpected edit")
    small = []
    for p in row["packets"]:
        if not p[0]:
            if p[1] != 25 or p[2]:
                raise ValueError("Unexpected opening")
        elif p[1] != 16:
            if p[1] != 8 or p[2] or p[0] >= first:
                raise ValueError("Shortened or misplaced speech")
            small.append(p[0] + 8)
    if edits:
        e = edits[0]
        if not (
            e["advance"] == 8
            and e["slack"] >= 0.70
            and (e["tick"] - 25) % 16 == 8
            and small == ([first] if changed else [e["tick"], e["tick"] + 8])
            and (not changed or first == e["tick"])
        ):
            raise ValueError("No matching divided packet")
    elif small or changed:
        raise ValueError("Unexplained boundary")


def source_control(root, job, modes=MODES, offset=0, *, dispatch=sent_speech):
    cut = job.endswith("cut")
    p = json.loads((root / job / "protocol.json").read_text())
    variants = json.loads((root / job / "graph.json").read_text())["variants"]
    prev = "packcut" if cut else "pack"
    previous = json.loads((root / prev / "protocol.json").read_text())
    recipe = json.loads((root / prev / "graph.json").read_text())["variants"]["joint7"]
    if not cut and offset:
        previous["phases"] = [x + offset for x in previous["phases"]]
    # Earlier "pack" predates the explicit original/full/trimmed switch.
    recipe.setdefault("decoder", "trimmed")
    if (
        p["methods"] != list(modes)
        or variants != dict.fromkeys(modes, recipe)
        or p["resolution"] != [512, 384]
        or p["compare_pcm"] != (None if cut else "gridlow")
        or any(p[f] != previous[f] for f in ("phases", "cut_ms", "traces"))
    ):
        raise ValueError("Changed source, schedule or render policy")
    original = rows(root / prev, "playback.jsonl", "turns")
    pcm = {r["name"]: r["input_sha"] for r in original if r["mode"] == "joint7"}
    entries = []
    for r in rows(root / job, "playback.jsonl", "turns"):
        if "shiftD" in modes:
            check_origin(r)
        sends = dispatch(r)
        first = sends[0]
        if (
            any(p["prefix_ticks"] for p in sends[1:])
            or first["response_start"] != 0
            or first["samples"] + 1920 * first["prefix_ticks"] > 16 * 1920
            or (not cut and r["input_sha"] != pcm[r["name"]])
        ):
            raise ValueError("Partial packet in the wrong place or new waveform")
        entries.append(
            {
                "case": r["name"],
                "phase": r["phase"],
                "mode": r["mode"],
                "prefix": first["prefix_ticks"],
                "end_tick": first["sent"] // 1920,
            }
        )
    return pd.DataFrame(entries)


def boundaries(turns, source, modes=MODES, phases=range(0, 32, 4)):
    """The first scheduled sound can only gain whole slots less retained quiet."""
    for table in (source, turns):
        cohort(table, case=SOURCES, phase=phases, mode=modes)
    x = turns.merge(source, on=PACKET, validate="1:1")
    if "removed" in x and not (
        x.removed.isin([0, 2]).all()
        and x.loc[x.removed.ne(0), "mode"].isin(["even7", "calm7"]).all()
    ):
        raise ValueError("Unexpected quiet contraction")
    if not (
        x.prefix.between(0, 8).all()
        and x.prefix[x["mode"] == "joint7"].eq(0).all()
        and x.insets.eq(x.prefix.gt(0)).all()
        and (x.end_tick - x.first_tick).eq(16).all()
        and (x.first_tick - 25 + x.get("removed", 0))
        .mod(16)
        .where(~x["mode"].isin(["shiftD", "reserveD"]), (x.first_tick - 25).mod(8))
        .eq(0)
        .all()
        and x.prefix[x["mode"].isin(["shiftD", "reserveD"])].eq(0).all()
        and np.isfinite(x[["delay", "marker", "after_voice", "first_tick", "prefix"]])
        .all()
        .all()
    ):
        raise ValueError("Inconsistent first-packet event")
    valid = x.partitioned.eq(1)
    if not np.allclose(x.loc[valid, STAGES].sum(axis=1), x.delay[valid], atol=0.1):
        raise ValueError("Broken additive latency stages")
    # A delivery gap may be before OR after onset. Keep its residual
    # rather than silently charging all stalls to the onset.
    x["first_sample"] = x.first_tick * 40 + x.prefix * 40 - x.marker
    x["pre_sound"] = x.delay - x.first_sample
    k = ["case", "phase"]
    base = x[x["mode"] == "joint7"][
        k + ["marker", "first_tick", "delay", "pre_sound", "gaps"]
    ]
    d = x.merge(base, on=k, validate="many_to_one", suffixes=("", "_base"))
    result = d.assign(
        slot_gain=(d.first_tick_base - d.first_tick) * 40,
        pad_cost=d.prefix * 40,
        gain=d.delay_base - d.delay,
        residual=d.pre_sound - d.pre_sound_base,
    )
    if not (
        np.allclose(d.marker, d.marker_base)
        and np.allclose(
            result.gain,
            result.slot_gain - result.pad_cost - result.residual,
            atol=0.02,
            rtol=0,
        )
        # Source-leading silence cancels. Either side can have a gap.
        # Bound positive differences by the trial, negative by its control.
        and result.residual.between(-d.gaps_base - 0.05, d.gaps + 0.05).all()
    ):
        raise ValueError("First-sound clock does not reconcile")
    return result[
        PACKET + ["prefix", "slot_gain", "pad_cost", "gain", "residual", "pre_sound"]
    ]


def bound(t):
    base = t[t["mode"] == "joint7"]
    cohort(base, case=SOURCES, phase=range(0, 32, 4))
    if not (
        base.voice.gt(0).all()
        and base.after_voice.gt(0).all()
        and np.allclose(base.delay, base.voice + base.after_voice, atol=0.1)
        and base.exact.all()
        and base.gaps.eq(0).all()
        and base.partitioned.eq(1).all()
    ):
        raise ValueError("Cannot bound a missing voice start or interrupted replay")
    print(
        "Median sound / voice event, ms. Zero-cost remainder ceiling",
        *np.round(
            [
                base.delay.median(),
                base.voice.median(),
                base.delay.median() / base.voice.median(),
            ],
            3,
        ),
    )
    print(
        base.groupby("case")[["delay", "answer_low", "answer_high", *STAGES]]
        .median()
        .round(1)
        .to_string()
    )
