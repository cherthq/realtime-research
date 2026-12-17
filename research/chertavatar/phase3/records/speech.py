"""A/V alignment, lip shape and quiet-region tests."""

import json

import numpy as np
import pandas as pd

from phase2 import analyze

from .. import media_clock, panels, report
from .common import KEY, cohort, finished


def check_media_clock(table):
    expected = [40 * i for i in media_clock.TICKS]
    v = table.sort_values("case")
    if (
        v["case"].astype(int).tolist() != [1, 2, 3, 4]
        or v.first_ms.tolist() != expected
        or not v.video_frames.eq(153 - v.first_ms // 40).all()
        or not v.lag_samples.eq(0).all()
        or not v.correlation.between(0.9, 1.000001).all()
        or not v.audio_samples.ge(6 * 48000).all()
    ):
        raise ValueError("Presentation timestamps disagree with the scoring clock")


def before_after_clock(root):
    """Sensitivity to assigning the first decoded frame to time zero."""
    from phase1 import timing

    rows = []
    for job in (
        "final",
        "align",
        "hold",
        "lips",
        "voicehold",
        "lipcue",
        "sinkpair",
        "stack",
    ):
        for r in analyze.rows(root / (job + "-sc"), "metrics.jsonl", "clips"):
            if not media_clock.origin(r["key"]):
                continue
            ticks = np.arange(len(r["gaps"]))
            keep = ticks[(89 + r["offset"] + ticks) % 25 != 24]
            for mode, record in (("rank", r), ("pts", media_clock.correct(r))):
                scores = timing(record, keep)
                rows.append(
                    dict(
                        job=job,
                        mode=mode,
                        **{k: r[k] for k in KEY},
                        **{
                            k: scores[k]
                            for k in (
                                "word_mae",
                                "quiet_n",
                                "false_open",
                                "absolute",
                                "edge",
                                "ref_edge",
                                "miss",
                            )
                        },
                        **report.reopening(record),
                    )
                )
    return pd.DataFrame(rows)


def verify_clock_pairs(clock, methods):
    if not methods.first_ms.eq(40 * methods.key.apply(media_clock.origin)).all():
        raise ValueError("Incorrect shape timebase")
    if sorted(clock.job.unique()) != sorted(
        ("final", "align", "hold", "lips", "voicehold", "lipcue", "sinkpair", "stack")
    ):
        raise ValueError("Missing frame-origin comparison")
    pairs = clock.groupby(["job", *KEY])
    if (
        set(clock["mode"]) != {"pts", "rank"}
        or not pairs["mode"].nunique().eq(2).all()
        or not pairs.size().eq(2).all()
        or not clock.key.str.startswith("case-1-").all()
    ):
        raise ValueError("Unmatched clock sensitivity")


def comparison_panel(root, job, control):
    finished(root, job, thermal=True)
    c, p, _ = report.comparison(root, job, control=control)
    if not c.same_rng.all():
        raise ValueError("Different noise consumption")
    return c.assign(job=job), report.timings(c, p).reset_index().assign(job=job)


def articulation(root, job):
    classes = pd.DataFrame(panels.validated(root, job))
    data = pd.DataFrame(analyze.rows(root / (job + "-shape"), "shape.jsonl", "clips"))
    labels = KEY + ["digest"]
    paired = data.merge(classes[labels + ["stress"]], on=labels, validate="1:1")
    if (
        len(paired) != len(classes)
        or len(paired) != len(data)
        or not paired["observed"].between(19, 20).all()
        or "first_ms" not in paired
        or not paired.first_ms.eq(40 * paired.key.apply(media_clock.origin)).all()
    ):
        raise ValueError("Incomplete shape comparison")
    return paired.drop(columns="digest").assign(job=job)


def studies(root, designs):
    clips, speed = zip(
        *(comparison_panel(root, *spec) for spec in designs), strict=True
    )
    return {"interventions": pd.concat(clips), "intervention_speed": pd.concat(speed)}


def lip_transfer(root, job="lipcue", control="lip0"):
    """Keep the control aligned with the independent moving-clock study."""
    from ..regions import REGIONAL

    combined = job in ("recheck", "mouthmap", "releasecue")
    source, base = ("bare", "joint") if combined else ("voicehold", "hold0")
    interval = combined or job == "dialog"
    trial = root / job
    spec = json.loads((trial / "protocol.json").read_text())
    if not (spec["cue_cache"] and spec["natural_cues"] and not spec["restart_only"]):
        raise ValueError("Use naturally triggered prompts")
    packets = analyze.rows(trial, "packets.jsonl")
    names = (*KEY, "tick")
    log = analyze.rows(trial, "intervals.jsonl" if interval else "prompts.jsonl")
    if any(any(a[k] != b[k] for k in names) for a, b in zip(log, packets, strict=True)):
        raise ValueError("Missing lip decision")
    calls = pd.DataFrame(log)
    index = [*report.KEYS, "tick"]
    dispatch = calls.pivot(index=index, columns="method", values="profile")
    if not dispatch.nunique(axis=1).eq(1).all() or dispatch.isna().any().any():
        raise ValueError("Prompts differ between lip arms")
    other = pd.DataFrame(analyze.rows(root / source, "positions.jsonl"))
    profiles = other[other.method == base].set_index(index).profile.sort_index()
    if not profiles.equals(dispatch[control].sort_index()):
        raise ValueError("Different cue schedule")
    if set(profiles.unique()) != {"quiet", "onset", "speaking"}:
        raise ValueError("Incomplete profile population")
    summary = (
        profiles.groupby(report.KEYS).value_counts().unstack(fill_value=0).reset_index()
    )

    def get(job, method):
        df = pd.DataFrame(panels.validated(root, job))
        return df[df.method == method].set_index(report.KEYS).sort_index()

    if interval:
        decisions = other[other.method == base].set_index(index).gated.to_dict()
        profile = {
            "cue0": (0, False),
            "cueSoft": (0.5, False),
            "cueFull": (1, False),
            "cueBefore": (1, True),
            "joint0": (0, False),
            "jointCue": (1, False),
            **dict.fromkeys(REGIONAL, (1, False)),
        }
        for r in log:
            if (
                r["lead"] != decisions[tuple(r[k] for k in index)]
                or len(r["idle"]) != 2
                or len(r["lead"]) != 2
                or not all(
                    not lead or idle
                    for lead, idle in zip(r["lead"], r["idle"], strict=True)
                )
                or (r["amount"], r["pre"]) != profile[r["method"]]
            ):
                raise ValueError("Incorrect interval gate")
        for field in ("idle", "lead"):
            binary = calls[field].apply(tuple)
            if not binary.groupby([calls[k] for k in index]).nunique().eq(1).all():
                raise ValueError("Different windows reached interval methods")
            count = calls[calls.method == control].copy()
            count[field] = count[field].apply(sum) * count.profile.ne("quiet")
            summary = summary.merge(
                count.groupby(report.KEYS)[field].sum().reset_index(),
                on=report.KEYS,
                validate="1:1",
            )

    a, b = get(source, base), get(job, control)
    if not a[["seed", "offset", "noise_sha"]].equals(
        b[["seed", "offset", "noise_sha"]]
    ):
        raise ValueError("Mismatched restarts")
    match = (a[["digest", "latent_sha"]] == b[["digest", "latent_sha"]]).rename(
        columns={"digest": "pixels", "latent_sha": "latent"}
    )
    if combined:
        match["full"] = a.full_sha.eq(b.full_sha)
    return summary.merge(match.reset_index(), on=report.KEYS, validate="1:1")


def verify_lip_cues(prompts, gates):
    expected = gates[gates.job == "voicehold"].set_index(report.KEYS).sort_index()
    observed = prompts.set_index(report.KEYS).sort_index()
    fields = ["quiet", "onset", "speaking"]
    if not observed[fields].equals(expected[fields]):
        raise ValueError("Matched speech input prompts required")


def quiet_gates(root, job):
    """Reconcile the per-window gate decision with actual rendered packets."""
    p = json.loads((root / job / "protocol.json").read_text())
    if job not in ("checkhold", "voicehold") or (
        p["natural_cues"] != (job == "voicehold")
        or p["freeze_text"] != (job == "checkhold")
        or p["restart_only"]
        or p["cue_cache"] != p["natural_cues"]
    ):
        raise ValueError("Different cue experiment")
    decisions = analyze.rows(root / job, "positions.jsonl")
    packets = analyze.rows(root / job, "packets.jsonl")
    result = []
    for b, r in zip(packets, decisions, strict=True):
        if (
            any(r[k] != b[k] for k in (*KEY, "tick"))
            or r["delay"] != {"hold0": 0, "hold4": 4}[r["method"]]
        ):
            raise ValueError("Missing quiet gate record")
        if len(r["gated"]) != 2 or not all(type(v) is bool for v in r["gated"]):
            raise ValueError("Expected two gate decisions per packet")
        result.append(
            {k: r[k] for k in (*KEY, "tick", "profile")}
            | {
                "mask": int(r["gated"][0]) + 2 * int(r["gated"][1]),
                "intervals": sum(r["gated"]),
            }
        )
    d = pd.DataFrame(result)
    if set(d.profile) != (
        {"speaking", "onset", "quiet"} if p["natural_cues"] else {"speaking"}
    ):
        raise ValueError("Cue coverage changed")
    groups = d.groupby([*report.KEYS, "tick"])
    if (
        not groups.size().eq(2).all()
        or not groups[["mask", "profile"]].nunique().eq(1).all().all()
    ):
        raise ValueError("Unmatched cue or gate")
    base = d[d.method == "hold0"].copy()
    for name in ("quiet", "onset", "speaking"):
        base[name] = base.profile.eq(name).astype(int)
    return (
        base.groupby(report.KEYS)
        .agg(
            windows=("tick", "size"),
            intervals=("intervals", "sum"),
            quiet=("quiet", "sum"),
            onset=("onset", "sum"),
            speaking=("speaking", "sum"),
        )
        .reset_index()
        .assign(job=job)
    )


def verify_gates(gates):
    keys = [f"case-{i}-{who}" for i in range(1, 5) for who in ("call02", "call07")]
    cohort(gates, job=["checkhold", "voicehold"], key=keys, shift=[2, 11, 18, 27])
    if (
        not gates.windows.eq(gates.quiet + gates.speaking + gates.onset).all()
        or not gates[gates.job == "checkhold"].quiet.eq(0).all()
        or not gates[gates.job == "checkhold"].onset.eq(0).all()
        or gates[gates.job == "voicehold"].quiet.sum() == 0
        or gates[gates.job == "voicehold"].onset.sum() == 0
        or not gates.groupby(report.KEYS)[["windows", "intervals"]]
        .nunique()
        .eq(1)
        .all()
        .all()
        or not gates.intervals.between(0, 2 * gates.windows).all()
        or gates.intervals.sum() == 0
    ):
        raise ValueError("Mismatched cue or gate populations")


def verify_angles(shapes, events, costs):
    protocols = {
        "align": ("align0 plus2 minus2 plus4 minus4", [0, 8, 16, 24]),
        "lips": ("lip0 lipSoft lipFull lipPast lipAbove", [0, 8, 16, 24]),
        "lipcue": ("lip0 lipSoft lipPast", [2, 11, 18, 27]),
        "dialog": ("cue0 cueSoft cueFull cueBefore", [2, 11, 18, 27]),
        "recheck": ("joint0 jointCue", [4, 13, 20, 29]),
        "sinkpair": ("balance ambient isolated", [0, 8, 16, 24]),
        "offset": ("align0 plus2 plus4", [2, 11, 18, 27]),
        "checkhold": ("hold0 hold4", [2, 11, 18, 27]),
        "voicehold": ("hold0 hold4", [2, 11, 18, 27]),
        "hold": ("hold0 hold2 hold4 hold6", [0, 2, 4, 7, 16, 18, 20, 23]),
        "calm": ("listen7 calmAll calmEarly calmMid calmLate", [2, 16, 24, 30]),
    }
    if any(set(t.job) != set(protocols) for t in (shapes, events, costs)):
        raise ValueError("Missing intervention trial")
    for job, (labels, phases) in protocols.items():
        arms = labels.split()
        keys = [
            f"case-{n}-{person}"
            for n in (
                range(1, 5)
                if job
                in ("offset", "checkhold", "voicehold", "lipcue", "dialog", "recheck")
                else (1,)
            )
            for person in ("call02", "call07")
        ]
        for frame in shapes, events:
            d = frame[frame.job == job]
            cohort(d, key=keys, shift=phases, method=arms)
            if not d.stress.eq(~d.key.str.startswith("case-1-")).all():
                raise ValueError("Recording status mismatch")
        cohort(costs[costs.job == job], method=arms)
    scoreable = shapes[shapes.missing == 0]
    if (
        not np.isfinite(scoreable[["center", "sides", "width", "velocity"]]).all().all()
        or not shapes.observed.between(19, 20).all()
        or not shapes.lag_ms.dropna().isin(range(-240, 241, 40)).all()
        or not shapes.zero.dropna().between(-1.00001, 1.00001).all()
    ):
        raise ValueError("Invalid shape result")
    if not events.same_rng.all() or not costs.p95.ge(costs.p50).all():
        raise ValueError("Noise trajectory or timing changed")
