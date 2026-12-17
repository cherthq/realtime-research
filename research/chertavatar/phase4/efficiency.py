"""Score changes to the fast renderer on matched speech and pause sequences.

All IQA and A/V inputs stay local. Only numeric summaries leave the run folder.
The four offsets share audio and identity. Report recording-conditioned
results and never treat those offsets as four independent speakers.
"""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase2.analyze import rows
from phase3 import panels, report, score_iqa, speech_report
from phase3.records import speech
from phase3.records.common import KEY, cohort, finished, pairing

from . import context_map, response
from .closing import GUARDS, SETTING, TAIL, permit, release_gain
from .context_map import READ
from .continuation import COORDINATES, LOOK
from .depth import CHECKS, NEW_SEED, OFF_GRID, PANELS, depths
from .natural import CASES
from .phaseangle import RESTART
from .quarter_input import REPEAT
from .solver_cue import ALLOCATION
from .studies import ARMS, BUDGET, DURATION, FOCUS_LAYERS, QUARTER

GRIDS = {**context_map.GRIDS, "completepcm": COORDINATES}
EDGES = (*PANELS, *CHECKS, "closing", "holdword", "solvergates", "tailgain")
DYNAMIC = ("factor", *EDGES)
QUALITY = ("energy", "phaseangle", "exclude", "factor")
SPEED = ("precision", "mixed", "tile512")
GROUP = ["job", "method"]
PHASES = [0, 8, 16, 24]
MEASURES = [
    "head",
    "shoulder",
    "excursion",
    "missing",
    "miss",
    "quiet_n",
    "false_open",
    "word_mae",
    "missed_active",
    "no_closure",
    "absolute",
    "signed",
    "stress",
    "luma_step_p95",
    "detail",
    "same_crop",
    "same_rng",
    "same_state",
]
CONDITIONS = {
    "energy": "energy",
    "tile512": "tile512",
    "phaseangle": "phaseangle",
    "exclude": "exclude",
    "factor": "factor",
    "closing": "closing",
    "holdword": "holdword",
    **{k: k for k in (*PANELS, *CHECKS)},
    "tailgain": "tailgain",
    "solvergates": "solvergates",
    "precision": "precision",
    "mixed": "mixed",
    **{k: k for k in GRIDS},
    "ref0": "fixed",
    "ref1": "one",
    "ref2": "two",
}


def shifts(job):
    if job in CHECKS or job in REPEAT:
        return OFF_GRID
    return (
        RESTART
        if job in DYNAMIC
        or job
        in (
            "gapcode",
            "origin2",
            "origin4",
            "bodykeys",
            "bodytext",
            "bodyfill",
            "bodydose",
            "bodyband",
            "striplight",
            "harmonic",
            *QUARTER,
            *DURATION,
            *BUDGET,
        )
        else PHASES
    )


def expected_blocks(job):
    # Counts over eight full recorded replays. Scoring trims their ends to
    # the common audible interval, while timing includes every generated block.
    if job in CHECKS:
        return 152
    return 160 if job in DYNAMIC else 158


def technical(root, job):
    label = "iq-" + job
    done = finished(root, label)
    t = pd.DataFrame(rows(root / label, "technical.jsonl", "rows"))
    cohort(t, key=CASES, method=ARMS[job], shift=shifts(job), width=[512, 640])
    if not (
        done["jobs"] == [job]
        and done["weights"] == score_iqa.SHA
        and len(t) == done["rows"]
        and t.n.eq(8).all()
        and t.panel.eq("clip").all()
        and t.job.eq(job).all()
        and np.isfinite(t[["mean", "spread", "minimum"]]).all().all()
        and t["mean"].ge(t.minimum).all()
        and t.spread.ge(0).all()
    ):
        raise ValueError("Unexpected MUSIQ sampling, weights or score")
    return (
        t.pivot(index=KEY, columns="width", values="mean")
        .rename(columns={512: "technical", 640: "larger"})
        .reset_index()
    )


def merge(data, borders, shapes, av, score):
    """All sources must cover exactly the original trial, down to the shift."""
    t = data[KEY + MEASURES]
    for part in (
        borders.groupby(KEY, as_index=False).max9.max(),
        shapes[KEY + ["center", "observed"]],
        av[KEY + ["windows", "distance", "lag_ms"]],
        score,
    ):
        t = t.merge(part, on=KEY, validate="1:1", how="outer")
    if len(t) != len(data) or t.isna().any().any():
        raise ValueError("Missing speech, seam or quality result")
    return t


def observations(root, job):
    obs = rows(root / job, "observations.jsonl")
    cohort(pd.DataFrame(obs), key=CASES)
    stats = []
    heads = []
    if job.startswith("ref"):
        selected = response.select(
            [d for d in response.read(root) if d["key"] in response.DESIGN],
            count=int(job[-1]),
        )
    if job == "mixed":
        from .sensitivity_design import selection

        groups = selection(root)
    for rec in obs:
        base = {"key": rec["key"], "job": job}
        if job == "energy":
            a = np.asarray(rec["entropy"])
            if (
                a.shape != (48, 32)
                or not np.isfinite(a).all()
                or np.abs(a).max() > 1.0001
            ):
                raise ValueError("Invalid measured head transport")
            for i, row in enumerate(a):
                heads.append(
                    dict(
                        **base,
                        layer=i,
                        mean=row.mean(),
                        sd=row.std(),
                        lo=row.min(),
                        hi=row.max(),
                    )
                )
            num = size = 0
        elif job in ("phaseangle", "exclude", "factor"):
            from .phaseangle import RADIANS, RADIUS

            if (rec["radians"], rec["radius"], rec["directions"]) != (
                RADIANS,
                RADIUS,
                3,
            ):
                raise ValueError("Different reference phase")
            if job in ("exclude", "factor") and (rec["rank"], rec["excluded"]) != (
                19,
                9,
            ):
                raise ValueError("Unverified phase constraint")
            num = size = 0
        elif job == "solvergates":
            if {k: tuple(v) for k, v in rec["allocation"].items()} != ALLOCATION:
                raise ValueError("Changed solver allocation")
            num = size = 0
        elif job in (*PANELS, *CHECKS):
            if rec["layers"] != {k: list(depths(k)) for k in ARMS[job]}:
                raise ValueError("Different text depth")
            num = size = 0
        elif job == "tailgain":
            if rec["tail"] != TAIL:
                raise ValueError("Different onset release rules")
            num = size = 0
        elif job == "holdword":
            if rec["guards"] != GUARDS:
                raise ValueError("Different word rule")
            num = size = 0
        elif job == "closing":
            if {k: tuple(v) for k, v in rec["edges"].items()} != SETTING:
                raise ValueError("Changed edge settings")
            num = size = 0
        elif job == "tile512":
            num = size = 0
        elif job in GRIDS:
            if {k: tuple(v) for k, v in rec["coordinates"].items()} != GRIDS[job]:
                raise ValueError("Changed visual context")
            if (
                job == "regional"
                and {k: tuple(v) for k, v in rec["regional"].items()} != READ
            ):
                raise ValueError("Changed motion clock")
            num = size = 0
        elif job in ("precision", "mixed"):
            if (
                job == "mixed"
                and {k: tuple(v) for k, v in rec["selection"].items()} != groups
            ):
                raise ValueError("Different protection policy")
            num = len(FOCUS_LAYERS)
            size = rec["bytes"]
            if (
                tuple(rec["layers"]) != FOCUS_LAYERS
                or size != num * (2 * 4096 * 16384 + 4 * (4096 + 16384))
                or bool(rec["built"]) != (rec is obs[0])
            ):
                raise ValueError("Incorrect frozen MLP range or packed weights")
        else:
            if tuple(map(tuple, rec["eligible"])) != selected or not selected:
                raise ValueError("Changed layer choice or ineligible reuse")
            num = len(selected)
            size = rec["bytes"]
        stats.append(
            dict(
                **base,
                probe_ms=rec["ms"],
                stage_ms=rec["stage"],
                modules=num,
                bytes=size,
            )
        )
    return pd.DataFrame(stats), pd.DataFrame(
        heads, columns=["key", "job", "layer", "mean", "sd", "lo", "hi"]
    ).astype({"layer": int, **dict.fromkeys(("mean", "sd", "lo", "hi"), float)})


def check_tails(root, proof, a, fields):
    """Every start switches at most one onset group compared with holdStart.

    This permits an independent check against a whole alternate trajectory
    from the prior trial. No splicing of pictures or audio is needed.
    """
    from collections import Counter

    events = Counter()
    affected = set()
    for r in rows(root / "mouthmap", "intervals.jsonl"):
        if r["method"] != "mouthCue" or r["profile"] == "quiet" or not any(r["idle"]):
            continue
        code = int(r["idle"][0]) + 2 * int(r["idle"][1])
        events[(r["profile"], code)] += 1
        if r["profile"] == "onset" and code == 2:
            key = (r["key"], r["shift"])
            if key in affected:
                raise ValueError("Different number of eligible tails")
            affected.add(key)
    if len(affected) != 16 or proof["admitted"] != proof["intervals"]:
        raise ValueError("Wrong tail population")
    usage = Counter()
    counts = {m: Counter() for m in TAIL}
    for m, profile, code, run, value, n in proof["schedule"]:
        if n < 1 or value != release_gain(m, profile, code, run):
            raise ValueError("Different measured tail gain")
        counts[m][(profile, code)] += n
        usage[m] += n * code.bit_count() * value
    if any(v != events for v in counts.values()) or dict(usage) != proof["applied"]:
        raise ValueError("Different region or timing")
    held = pd.DataFrame(panels.validated(root, "holdword")).set_index(
        ["key", "shift", "method"]
    )
    current = a.set_index(["key", "shift", "method"])
    for key, s, m in current.index:
        if m == "joint":
            continue
        selected = (key, s) in affected
        if not selected or m == "tailFull":
            prior = held.loc[(key, s, "cueLip" if selected else "holdStart"), fields]
            if not prior.equals(current.loc[(key, s, m), fields]):
                raise ValueError("The expected unchanged trajectory differs")


def inputs(root, job, control="paired512"):
    s = json.loads((root / job / "protocol.json").read_text())
    done = finished(root, job, thermal=True)
    a = pd.DataFrame(panels.validated(root, job))
    dynamic = job in DYNAMIC
    if not (
        len(a) == done["clips"]
        and (s["width"], s["height"]) == (512, 384)
        and s["seed_offset"]
        == (NEW_SEED if job in CHECKS else (86203 if dynamic else 30001))
        and tuple(s["methods"]) == ARMS[job]
        and s["family"] == CONDITIONS[job]
        and s["freeze_text"] == (not dynamic)
        and s["cue_cache"] == dynamic
        and s["pixels"]
        and s["reuse_history"] == "single"
        and s["av_rows"]
        and (s["prepared_audio"] is None if dynamic else s["prepared_audio"] == "graph")
    ):
        raise ValueError("Unexpected experiment design")
    cohort(a, key=CASES, method=ARMS[job], shift=shifts(job))
    if job in ("phaseangle", "exclude"):
        count = 2 + int(a.loc[a.method.eq("joint"), "ms"].map(len).sum())
        if (
            done["interventions"] != dict.fromkeys(ARMS[job], count)
            or done["graphs"]["eager"]
        ):
            raise ValueError("Missing phase intervention")
    if job == "tile512" and not (
        done["interventions"].get("dense", 0) > 0
        and not done["interventions"].get("masked")
        and set(done["variants"]) == {"tile"}
        and done["variants"]["tile"]["shared_text"]
        and not done["variants"]["tile"]["eager"]
        and not done["graphs"]["eager"]
    ):
        raise ValueError("Video attention trial was not captured")
    if job == "short":
        meta = done["interventions"]
        observed = 2 + int(a.loc[a.method.eq("joint"), "ms"].map(len).sum())
        if not (
            meta["retimed"] == observed
            and meta["shifted"] == observed * 2
            and all(
                meta[name]["schedule_fills"] == 2
                and meta[name]["schedule_changes"] == 0
                and meta[name]["schedule_hits"] == 2 * (count - 1)
                for name, count in [("schedule", observed), ("ordinary", 3 * observed)]
            )
            and done["graphs"]["eager"] == 0
        ):
            raise ValueError("Incorrect schedule reuse, coordinate change or row count")
    if job == "regional":
        meta = done["interventions"]
        observed = 2 + int(a.loc[a.method.eq("joint"), "ms"].map(len).sum())
        local = pd.DataFrame(meta["local"])
        cohort(local, portrait=["call02", "call07"], method=READ)
        if not (
            not done["graphs"]["eager"]
            and meta["counts"] == dict.fromkeys(READ, observed)
            and meta["shifted"] == meta["retimed"] == observed
            and all(
                meta[k]["schedule_fills"] == 2
                and meta[k]["schedule_changes"] == 0
                and meta[k]["schedule_hits"] == 2 * (observed - 1)
                for k in ("ordinary", "schedule")
            )
            and local.groupby("method")["count"].sum().eq(observed).all()
            and local.schedule_hits.eq(2 * (local["count"] - 1)).all()
            and local.schedule_fills.eq(2).all()
            and local.schedule_changes.eq(0).all()
        ):
            raise ValueError("Missing regional clock or shared schedules")
    if job == "offsets":
        check_schedules(done, 2 + int(a.loc[a.method.eq("joint"), "ms"].map(len).sum()))
    if job in ("precision", "mixed") and (
        set(done["variants"]) != set(ARMS[job])
        or not all(
            info["shared_text"] == (k != "joint") and info["eager"] == 0
            for k, info in done["variants"].items()
        )
    ):
        raise ValueError("Duplicate text projection or coverage loss")

    fields = [
        "seed",
        "offset",
        "first_ticks",
        "pause",
        "digest",
        "full_sha",
        "noise_sha",
        "latent_sha",
    ]

    def baseline(t):
        return t[t.method == "joint"].set_index(KEY).sort_index()[fields]

    if job in CHECKS:
        proof = done["interventions"]
        n = 2 + int(a.loc[a.method.eq("joint"), "ms"].map(len).sum())
        exposure = proof["intervals"]
        if not (
            not done["graphs"]["eager"]
            and not s["swap_cues"]
            and s["seed"] == 72591
            and proof["calls"] == dict.fromkeys(ARMS[job], n)
            and set(exposure) == set(ARMS[job])
            and len(set(exposure.values())) == 1
            and min(exposure.values()) > 0
            and proof["admitted"] == exposure
            and proof["applied"]["tailRamp"] > 0
            and proof["layers"] == {k: list(depths(k)) for k in ARMS[job]}
            and proof["bound"]
            == list(depths("band28" if job == "cuethin" else "tailRamp"))
        ):
            raise ValueError("Changed exposure on the fresh phases")
        if job == "cuethin":
            other = pd.DataFrame(panels.validated(root, "cuefresh"))
            other = other[other.method.isin(ARMS[job])]
            if (
                not a.set_index(KEY)
                .sort_index()[fields]
                .equals(other.set_index(KEY).sort_index()[fields])
            ):
                raise ValueError("Unequal compact render, state or random stream")
        return
    if dynamic:
        prior = pd.DataFrame(panels.validated(root, "mouthmap"))
        proof = done["interventions"]
        events = {int(v) for v in proof["intervals"].values()}
        elapsed = sum(
            sum(t["idle"])
            for t in rows(root / "mouthmap", "intervals.jsonl")
            if t["method"] == "joint0"
        )
        if not (
            not done["graphs"]["eager"]
            and not s["swap_cues"]
            and proof["calls"] == dict.fromkeys(ARMS[job], 322)
            and set(proof["intervals"]) == set(ARMS[job])
            and len(events) == 1
            and elapsed <= min(events) <= elapsed + 4
        ):
            raise ValueError("Unmatched phase and cue interventions")
        refs = [("joint", "joint0"), ("cueLip", "mouthCue")]
        if job in PANELS:
            refs = [("joint", "joint"), ("tailRamp", "tailRamp")]
            prior = pd.DataFrame(
                panels.validated(root, "cueread" if job == "cuelast" else "tailgain")
            )
            if job == "cuelast":
                refs.append(("band28", "band28"))
            if (
                proof["layers"] != {k: list(depths(k)) for k in PANELS[job]}
                or proof["admitted"] != proof["intervals"]
                or proof["applied"].get("joint") != 0
                or proof["applied"]["tailRamp"] <= 0
            ):
                raise ValueError("Wrong depth exposure")
        if job == "tailgain":
            refs = refs[:1]
            check_tails(root, proof, a, fields)
        if job == "solvergates":
            activated = sum(
                sum(row["idle"])
                for row in rows(root / "mouthmap", "intervals.jsonl")
                if row["method"] == "mouthCue" and row["profile"] != "quiet"
            )
            target = {
                m: [a * activated, b * activated] for m, (_, a, b) in ALLOCATION.items()
            }
            if (
                proof["admitted"] != proof["intervals"]
                or not activated
                or proof["applied"] != target
            ):
                raise ValueError("Wrong solver exposures")
        if job == "holdword":
            events = [
                r
                for r in rows(root / "mouthmap", "intervals.jsonl")
                if r["method"] == "mouthCue"
            ]
            needed = {
                method: sum(
                    sum(row["idle"])
                    for row in events
                    if permit(
                        method,
                        row["profile"],
                        int(row["idle"][0]) + 2 * int(row["idle"][1]),
                    )
                )
                for method in GUARDS
            }
            if (
                not all(
                    proof["applied"].get(m, 0) == count for m, count in needed.items()
                )
                or proof["admitted"] != proof["intervals"]
            ):
                raise ValueError("Unexpected word protection schedule")
        if job == "closing":
            refs.append(("allQuiet", "jointCue"))
            admitted = proof["admitted"]
            applied = proof["applied"]
            if not (
                set(admitted) == set(SETTING)
                and len(set(admitted.values())) == 1
                and set(applied) == {k for k, v in SETTING.items() if v[1]}
                and len(set(applied.values())) == 1
                and 0 < min(applied.values()) <= min(admitted.values())
            ):
                raise ValueError("Unpaired speech-edge cue")
        for now, original in refs:

            def arm(frame, name):
                return (
                    frame[frame.method == name]
                    .set_index(["key", "shift"])
                    .sort_index()[fields]
                )

            if not arm(a, now).equals(arm(prior, original)):
                raise ValueError("Changed mouth-only or unconditioned comparison")
        return

    if job == "completepcm":
        previous = pd.DataFrame(panels.validated(root, "short"))
        index = ["key", "shift"]
        subset = a[a.method.eq("omit3")].set_index(index)[fields].sort_index()
        old = (
            previous[previous.method.eq("omit3")].set_index(index)[fields].sort_index()
        )
        if (
            done["graphs"]["eager"]
            or done["interventions"]["ticks"] != LOOK
            or not a.first_ticks.eq(a.method.map(LOOK) + 16).all()
            or not subset.equals(old)
        ):
            raise ValueError("Missing audio bound or changed zero completion")
    prior = pd.DataFrame(panels.validated(root, control))
    if job == "regional":
        earlier = pd.DataFrame(panels.validated(root, "short"))

        def corrected(t):
            return t[t.method == "retime3"].set_index(KEY).sort_index()[fields]

        if not corrected(a).equals(corrected(earlier)):
            raise ValueError("Unmatched globally retimed control")
    if job == "exclude":
        earlier = pd.DataFrame(panels.validated(root, "phaseangle"))

        def coarse(t):
            return t[t.method == "coarse"].set_index(KEY).sort_index()[fields]

        if not coarse(a).equals(coarse(earlier)):
            raise ValueError("Phase control drifted")
    if not baseline(a).equals(baseline(prior)):
        raise ValueError("Different control input, full RGB, state or random stream")


def check_schedules(done, observed):
    schedules = done["interventions"]
    if done["graphs"]["eager"] or set(schedules) != set(GRIDS["offsets"]):
        raise ValueError("Shifted schedule coverage")
    for method, meta in schedules.items():
        if not (
            meta["schedule_fills"] == 2
            and meta["schedule_changes"] == 0
            and meta["schedule_hits"] == 2 * (observed - 1)
            and (method == "joint" or meta["shifted"] == meta["retimed"] == observed)
        ):
            raise ValueError("Shifted schedules shared state or missed a call")


def trial(root, job):
    inputs(root, job)
    speed = pairing(root, job)
    looks = {k: v[0] for k, v in GRIDS[job].items()} if job in GRIDS else None
    data, _, bounds = report.comparison(root, job, control="joint", looks=looks)
    with patch.dict(speech_report.CHECKS, {job: ARMS[job]}):
        av = speech_report.trial(root, job)
    merged = merge(
        data, bounds, speech.articulation(root, job), av, technical(root, job)
    )
    stats, heads = observations(root, job)
    return merged.assign(job=job), speed, stats, heads


def export(root, jobs):
    parts = zip(*(trial(root, j) for j in jobs), strict=True)
    return {
        "screen_" + k: pd.concat(v, ignore_index=True)
        for k, v in zip(("cases", "speed", "calibration", "heads"), parts, strict=True)
    }


def validate(data, speed, stats, heads, jobs):
    if (
        not jobs
        or len(set(jobs)) != len(jobs)
        or set(data.job) != set(jobs)
        or set(stats.job) != set(jobs)
        or set(speed.job) != set(jobs)
    ):
        raise ValueError("Unexpected research panel")
    cohort(
        heads, job=["energy"] if "energy" in jobs else [], key=CASES, layer=range(48)
    )
    for j in jobs:
        d, s, q = [a[a.job == j] for a in (data, speed, stats)]
        cohort(d, key=CASES, shift=shifts(j), method=ARMS[j])
        cohort(s, method=ARMS[j])
        cohort(q, key=CASES)
        if not (
            q.modules.nunique() == q.bytes.nunique() == 1
            and bool(q.modules.iloc[0])
            == bool(q.bytes.iloc[0])
            == (j not in ("tile512", *EDGES, *QUALITY, *GRIDS))
            and (q[["modules", "bytes"]] >= 0).all().all()
            and q.modules.le(90).all()
            and d[d.method == "joint"][["same_crop", "same_state"]].all().all()
            and d.groupby(["key", "shift"]).quiet_n.nunique().eq(1).all()
        ):
            raise ValueError("Inconsistent controls, regions or labels")
    for group in (data, speed, stats, heads):
        a = group.drop(columns=["key", "method", "job"], errors="ignore")
        if not np.isfinite(a.to_numpy(dtype=float)).all():
            raise ValueError("Undefined screen result")
    if not (
        data.same_rng.all()
        and data.stress.eq(~data.key.str.startswith("case-1-")).all()
        and data.observed.between(19, 20).all()
        and data.false_open.between(0, data.quiet_n).all()
        and data.lag_ms.abs().le(240).all()
        and data.lag_ms.mod(40).eq(0).all()
        and data.windows.eq(
            data.key.str[5].astype(int).map(speech_report.SAMPLES)
        ).all()
        and data[
            [
                "head",
                "shoulder",
                "excursion",
                "word_mae",
                "center",
                "detail",
                "distance",
                "max9",
            ]
        ]
        .gt(0)
        .all()
        .all()
        and speed.blocks.eq(speed.job.map(expected_blocks)).all()
        and speed.p95.ge(speed.p50).all()
        and speed.p50.gt(0).all()
        and speed.late.between(0, 2 * speed.blocks).all()
        and stats.probe_ms.ge(0).all()
        and stats[~stats.job.isin(("precision", "mixed"))].probe_ms.gt(0).all()
        and stats.groupby("job").probe_ms.max().gt(0).all()
        and stats.stage_ms.ge(0).all()
        and heads.lo.between(-1.0001, heads["mean"]).all()
        and heads.hi.between(heads["mean"], 1.0001).all()
        and heads.sd.between(0, 1.0001).all()
    ):
        raise ValueError("Invalid support, probe, timing or metric")


def summary(data, speed, base="joint"):
    """Evaluate each gate in both the screened and stress sets."""
    s = (
        data.assign(abs_sync=data.lag_ms.abs())
        .groupby(["job", "stress", "method"])
        .agg(
            n=("key", "size"),
            missed=("missed_active", "sum"),
            unclosed=("no_closure", "sum"),
            missing=("missing", "sum"),
            opened=("false_open", "sum"),
            quiet=("quiet_n", "sum"),
            word=("word_mae", "median"),
            gap=("center", "median"),
            head=("head", "median"),
            shoulder=("shoulder", "median"),
            mouth=("excursion", "median"),
            sync=("abs_sync", "mean"),
            sync50=("abs_sync", "median"),
            distance=("distance", "mean"),
            detail=("detail", "median"),
            brightness=("luma_step_p95", "median"),
            seam=("max9", "median"),
            worst=("max9", "max"),
            quality=("technical", "median"),
            large=("larger", "median"),
        )
        .reset_index()
        .merge(speed, on=GROUP, validate="m:1")
    )
    gates = []
    for (job, stress), part in s.groupby(["job", "stress"]):
        panel = part.set_index("method")
        b = panel.loc[base]
        for method, m in panel.iterrows():
            speed_ok = (
                m.p95 <= b.p95 * 1.05
                if job in (*QUALITY, *EDGES, *GRIDS)
                else m.p95 <= b.p95 * 0.97 and m.p50 <= b.p50 * 0.97
            )
            gates.append(
                {
                    "job": job,
                    "stress": stress,
                    "method": method,
                    "runtime": speed_ok and not m.late,
                    "motion": all(
                        m[k] >= 0.9 * b[k]
                        and (job not in DYNAMIC or m[k] <= 1.15 * b[k])
                        for k in ("head", "shoulder", "mouth")
                    ),
                    "sync_ok": (
                        m.sync <= b.sync + 5.000001
                        if job in (*QUALITY, *EDGES, *GRIDS)
                        else m.sync50 <= b.sync50 + 5.000001
                    ),
                    "speech": m.missed <= b.missed
                    and m.unclosed <= b.unclosed
                    and m.missing <= b.missing
                    and m.opened * (2 if job in DYNAMIC else 1) <= b.opened
                    and m.word <= 1.05 * b.word
                    and m.gap <= 1.05 * b.gap,
                    "appearance": (
                        m.seam <= b.seam * 1.05
                        and m.worst <= b.worst * 1.05
                        and (
                            job not in (*QUALITY, *SPEED, *EDGES, *GRIDS)
                            or m.brightness <= 1.05 * b.brightness
                            and m.detail
                            >= b.detail
                            * (0.95 if job in (*SPEED, *EDGES, *GRIDS) else 1.0)
                        )
                    ),
                }
            )
    return s.merge(pd.DataFrame(gates), on=["job", "stress", "method"], validate="1:1")


def gains(data, job, base="joint"):
    """Pair each input before aggregating. Range of leave-one-recording-out medians."""
    t = data[data.job == job]
    contrasts = []
    for metric in ("technical", "larger"):
        scores = t.pivot(index=["key", "shift"], columns="method", values=metric)
        if scores.empty or scores.isna().any().any():
            raise ValueError("Unpaired scores")
        key = scores.index.get_level_values("key")
        audio = key.str[5]
        people = key.str[-6:]
        for method in scores:
            if method == base:
                continue
            diff = scores[method] - scores[base]
            vals = [diff[audio != a].median() for a in sorted(set(audio))]
            vs = [
                float((scores[method] - scores[other]).median())
                for other in scores
                if other not in (base, method)
            ]
            portraits = diff.groupby(people).median()
            contrasts.append(
                {
                    "job": job,
                    "method": method,
                    "panel": metric,
                    "delta": diff.median(),
                    "wins": int((diff > 0).sum()),
                    "n": len(diff),
                    "call02": portraits["call02"],
                    "call07": portraits["call07"],
                    "lower": min(vals),
                    "upper": max(vals),
                    "beats_peers": all(x > 0 for x in vs),
                }
            )
    return pd.DataFrame(contrasts)


def image_ok(job, r):
    if job in QUALITY:
        return (
            r.delta >= 0.5
            and r.wins >= 24
            and min(r.call02, r.call07) > 0
            and (job == "factor" or r.beats_peers)
        )
    if job in (*SPEED, *EDGES, *GRIDS):
        return min(r.call02, r.call07, r.delta) >= -0.50
    return True


def protects_both(row):
    return min(row.delta, row.call02, row.call07) > 0


def scale_gate(data, results, active):
    # Report the second scale on every run, enforce the explicit transfer
    # requirement on the crossed design. Compare a combined intervention
    # with its own prompt-only control instead of just a weaker baseline.
    large = results[results.panel == "larger"].set_index(GROUP)
    cue = None
    if "factor" in set(active.job):
        cue = gains(data, "factor", "cueLip").set_index(["method", "panel"])
    audit = []
    for r in active.itertuples():
        transfer = protects_both(large.loc[(r.job, r.method)])
        vs_cue = None
        if r.job == "factor" and r.method in {"guided", "bothLip"}:
            vs_cue = all(
                protects_both(cue.loc[(r.method, k)]) for k in ("technical", "larger")
            )
        audit.append(
            {
                "job": r.job,
                "method": r.method,
                "both_larger": transfer,
                "beats_cue": vs_cue,
                "transfer_ok": r.job != "factor" or (transfer and vs_cue is True),
            }
        )
    return active.merge(pd.DataFrame(audit), on=GROUP, validate="1:1")


def audit(data, speed, stats, heads, jobs):
    validate(data, speed, stats, heads, jobs)
    table = summary(data, speed)
    results = pd.concat([gains(data, job) for job in jobs])
    gates = (
        table.groupby(GROUP)[["runtime", "motion", "sync_ok", "speech", "appearance"]]
        .all()
        .reset_index()
    )
    active = results[results.panel == "technical"].merge(
        gates, on=GROUP, validate="1:1"
    )
    active["image_ok"] = [image_ok(r.job, r) for r in active.itertuples()]
    active = scale_gate(data, results, active)
    active["pass_all"] = active[
        [
            "image_ok",
            "transfer_ok",
            "runtime",
            "motion",
            "sync_ok",
            "speech",
            "appearance",
        ]
    ].all(axis=1)
    return table, results, active
