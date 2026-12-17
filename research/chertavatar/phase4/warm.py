"""Compare service demand and reply clocks in a matched 2 x 3 experiment."""

import json

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3.records.common import cohort
from phase3.records.playout import playback

from .waiting import MODES, PACKET, SOURCES, boundaries, source_control

HOT = ("hot7", "early7", "earlyb7")
LABELS = dict(zip(HOT, MODES, strict=True))
TRIAL = tuple(i for k in zip(MODES, HOT, strict=True) for i in k)
CUTS = {16: 347, 0: 35, 24: 185, 8: 500, 20: 635, 26: 80, 30: 1015, 14: 1265}


def matched_prefix(r, known, hot=HOT):
    """Verify the actual delivered payload, including cuts and speculation."""
    events = [e for e in r["events"] if e["event"] == "opening_hit"]
    n = 0
    for e in events:
        if (
            e["start"] != n
            or e["ticks"] != (32 if n else 25)
            or e["elapsed"] <= 0
            or n + e["ticks"] > 185
        ):
            raise ValueError("Replayed or misaligned quiet packet")
        n += e["ticks"]
    if (r["mode"] in hot) != bool(n):
        raise ValueError("Wrong cache policy")
    # Even an abandoned half counts in requested work, never as a delivered hit.
    sent = 0
    for packet, digest in zip(r["packets"], r["video_digests"], strict=True):
        start, width, speech, *rest = packet
        if speech or start >= (n or 185):
            break
        if (
            start != sent
            or width != (16 if sent else 25)
            # Only cached hits require epoch zero. A fresh render can be
            # silent just after receipt and still match byte for byte.
            or (n > 0 and rest[-1] != 0)
            or known.setdefault(sent, digest) != digest
        ):
            raise ValueError("Opening changed before departure")
        sent += width
    return {
        "case": r["name"],
        "mode": r["mode"],
        "phase": r["phase"],
        "first_video": r["video_ready_ms"],
        "issued": n,
        "hit_ticks": sent if n else 0,
        "checked": sent,
        "hits_ms": sum(e["elapsed"] * 1000 for e in events),
        "dispatch_ms": r["dispatch_ms"],
    }


def export(root, *, prefix="warm", labels=LABELS, modes=TRIAL):
    turns = prefix + "turn"
    cuts = prefix + "cut"
    d = playback(root, (turns,), (cuts,), control="joint7")
    known = {}
    for job, name in ((turns, "turns"), (cuts, "cuts")):
        config = json.loads((root / job / "warmup.json").read_text())
        if (
            config["policies"] != labels
            or config["expires"] != 185
            or len(config["steps_ms"]) != 6
            or min(config["steps_ms"]) <= 0
        ):
            raise ValueError("Changed quiet path")
        source = source_control(root, job, modes)
        info = pd.DataFrame(
            [
                matched_prefix(r, known, labels)
                for r in rows(root / job, "playback.jsonl", "turns")
            ]
        )
        frame = d[name].rename(columns={"method": "mode"})
        if prefix == "warm":
            frame["construction_ms"] = config["prime_ms"]
        if name == "turns":
            source = boundaries(frame, source, modes)
        d[name] = frame.merge(source, on=PACKET, validate="1:1").merge(
            info, on=PACKET, validate="1:1"
        )
    return {prefix + "_" + k: v for k, v in d.items()}


def compare(turns, cuts, sound, movies, *, prefix="warm", labels=LABELS, modes=TRIAL):
    cohort(turns, case=SOURCES, mode=modes, phase=range(0, 32, 4))
    cohort(cuts, case=["answer"], mode=modes, phase=CUTS)
    for d, variants in ((movies, modes), (sound, modes[1:])):
        cohort(d[d.job == prefix + "turn"], method=variants, name=SOURCES, phase=[16])
        cohort(d[d.job == prefix + "cut"], method=modes, name=["answer"], phase=[16])
        if set(d.job) != {prefix + "turn", prefix + "cut"}:
            raise ValueError("Bad prefix playback movies")
    if not (
        cuts.cut.eq(cuts.phase.map(CUTS)).all()
        and np.allclose(turns.dispatch, turns.dispatch_ms)
        and np.allclose(
            turns.gain, turns.slot_gain - turns.pad_cost - turns.residual, atol=0.02
        )
    ):
        raise ValueError("Traffic or cut time mismatch")
    for d in (turns, cuts):
        on = d["mode"].isin(labels)
        if not (
            d.first_video.gt(0).all()
            and d.issued.isin([0, 25, 57, 89, 121, 153, 185]).all()
            and d.checked.isin(range(25, 186, 16)).all()
            and d.hit_ticks.le(d.issued).all()
            and d.hit_ticks.eq(d.checked.where(on, 0)).all()
            and d.issued.gt(0).eq(on).all()
            and d.hits_ms.gt(0).eq(on).all()
            and d.hits_ms.le(d.dispatch_ms).all()
        ):
            raise ValueError("Wrong prefix count or budget")
    items = []
    for m in modes:
        g = turns[turns["mode"] == m].set_index(["case", "phase"]).sort_index()
        control = labels.get(m, m)
        ref = turns[turns["mode"] == control].set_index(["case", "phase"]).loc[g.index]
        c = cuts[cuts["mode"] == m].set_index("phase").sort_index()
        diff = ref.delay - g.delay
        items.append(
            {
                "method": m,
                "video": g.first_video.median(),
                "video95": g.first_video.quantile(0.95),
                "work": g.dispatch.median(),
                "ms_saved": (ref.dispatch - g.dispatch).median(),
                "used": g.hit_ticks.median(),
                "issued": g.issued.median(),
                "p50": g.delay.median(),
                "p95": g.delay.quantile(0.95),
                "gain": diff.mean(),
                "earlier": (diff > 0.05).sum(),
                "later": (diff < -0.05).sum(),
                "clean": (
                    g.exact & ~g[["gaps", "inserted", "overlap", "late"]].any(axis=1)
                ).sum(),
                "cuts": (
                    ~c[
                        ["late_speech_packets", "sent_prefix_error", "sound_after_mute"]
                    ].any(axis=1)
                ).sum(),
                "hold": c.hold_ms.max(),
                "max_old": c.old_motion.max(),
            }
        )
    return pd.DataFrame(items)


def work(turns):
    """Sum completed dispatches across matched first turns, including speech.

    Charge the common, early construction once to the hot variant only.
    A budget using elapsed renderer requests is not billed GPU utilization.
    """
    keep = turns[turns["mode"].isin(("joint7", "hot7"))]
    cohort(keep, case=SOURCES, mode=("joint7", "hot7"), phase=range(0, 32, 4))
    t = keep.pivot(index=["case", "phase"], columns="mode", values="dispatch_ms")
    prime = keep.construction_ms
    if (
        prime.nunique() != 1
        or not np.isfinite(prime).all()
        or prime.le(0).any()
        or not np.isfinite(t).all().all()
        or t.le(0).any().any()
    ):
        raise ValueError("Missing opening charge or dispatch")
    build = prime.iloc[0]
    result = []
    for key, p in [*t.groupby(level="case"), ("all", t)]:
        direct, cached = p.joint7.sum(), p.hot7.sum()
        saving = direct - cached
        result.append(
            {
                "case": key,
                "turns": len(p),
                "direct_ms": direct,
                "cached_ms": cached,
                "construct_ms": build,
                "warm_ratio": direct / cached,
                "one_build_ratio": direct / (cached + build),
                "always_rebuild_ratio": direct / (cached + build * len(p)),
                "uses_to_break_even": int(np.ceil(build * len(p) / saving))
                if saving > 0
                else np.inf,
                "fewer_ms": int(p.hot7.lt(p.joint7).sum()),
            }
        )
    return pd.DataFrame(result).set_index("case")
