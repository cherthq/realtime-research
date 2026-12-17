"""Paired movies and numerical points in one private, offline viewer.

Run beside the actual media. The page can use only selected replay files.
It never embeds a prompt, credentials, transcripts, names from input paths,
caller identifiers, WAVs or raw predictions. Do not publish its directory.
"""

import argparse
import base64
import json
import math
import re
from pathlib import Path

import numpy as np

from phase2.analyze import rows
from phase3.axis_design import BLOCKS, CONFIRM, PAIRED, TRAILING
from phase3.review import PORTRAITS

from .pause_pixels import PAIR, time_grid

TARGET = "review4"
PANELS = {
    "precision": ("FP8", "joint", "fast", ["BF16", "Fast FP8"]),
    "mixed": ("Protected layers", "joint", "protected", ["BF16", "Selective FP8"]),
    "offsets": ("Time shift", "joint", "retime5", ["280 ms ahead", "200 ms ahead"]),
    "regional": (
        "Mouth timing",
        "joint",
        "lagBody",
        ["280 ms ahead", "Regional 120 ms"],
    ),
    "completepcm": (
        "Short audio input",
        "joint",
        "omit5",
        ["280 ms ahead", "200 ms ahead"],
    ),
    "bodyband": (
        "Motion in decoder features",
        "joint",
        "bandBody",
        ["Unchanged decoder", "Filtered torso features"],
    ),
    "bodytext": (
        "Separate torso prompt",
        "joint",
        "talkBody",
        ["Ordinary prompt", "Speaking cue below face"],
    ),
    "bodykeys": (
        "Torso attention",
        "joint",
        "bodyRead",
        ["Original attention", "Observed sound only"],
    ),
    "bodydose": (
        "Adding four real audio ticks",
        "joint",
        "fourMore",
        ["23 ticks of audio", "27 ticks of audio"],
    ),
    "bodyfill": (
        "Motion from past sound",
        "joint",
        "pastTail",
        ["Blank tail", "Previous sound"],
    ),
    "striplight": (
        "Shoulder controls",
        "joint",
        "noOutput",
        ["Split renderer", "Effects off"],
    ),
    "harmonic": (
        "Torso motion",
        "joint",
        "lastPair",
        ["Split renderer", "Second pass"],
    ),
    "cuelast": (
        "Guard the word",
        "joint",
        "hold28",
        ["Default cue", "Four guarded layers"],
    ),
    "cuefresh": (
        "New timings",
        "joint",
        "hold28",
        ["Default cue", "Four guarded layers"],
    ),
    "cueread": (
        "Quiet text layers",
        "joint",
        "middle8",
        ["Default cue", "Middle eight"],
    ),
    "short": ("Audio context", "joint", "retime3", ["280 ms ahead", "120 ms ahead"]),
    "mouthmap": ("Pauses", "joint0", "jointCue", ["Default cue", "Local time cue"]),
    "tile512": ("Video attention", "joint", "tile", ["Default", "cuDNN"]),
    "exclude": (
        "Mouth protection",
        "joint",
        "avoidLip",
        ["Independent", "Constrained phase"],
    ),
    "solvergates": (
        "Solver timing",
        "joint",
        "secondLip",
        ["Default cue", "Second pass only"],
    ),
    "gapcode": (
        "Decoder control",
        "joint",
        "gapDown",
        ["Original codes", "Mouth direction"],
    ),
    "tailgain": (
        "After voice stops",
        "joint",
        "tailRamp",
        ["Default cue", "Quiet tail"],
    ),
    "holdword": (
        "Speech onset",
        "joint",
        "holdStart",
        ["Default cue", "Protect onset"],
    ),
    "closing": (
        "End of speech",
        "joint",
        "edgeQuarter",
        ["Default cue", "Earlier closure"],
    ),
    "factor": (
        "Voice and image",
        "joint",
        "guided",
        ["Dynamic cues", "Portrait and mouth"],
    ),
    "phaseangle": (
        "Spatial prior",
        "joint",
        "coarse",
        ["Independent", "Portrait phase"],
    ),
    "energy": ("Attention", "joint", "energy", ["Default", "Adjusted attention"]),
}
PAIRS = {"mouthmap": "mouthpair"}
NAMES = {"math": "Arithmetic", "answer": "Explanation", "search": "Search"}
SCHEDULE = {
    "isolate": {"joint7": "Baseline"},
    "idleturn": {
        "joint7": "Timing control",
        "even7": "Even skips",
        "calm7": "Quiet skips",
    },
    "idleother": {
        "joint7": "New timing",
        "even7": "Even timing",
        "calm7": "Quiet timing",
    },
    "stageturn": {
        "joint7": "Live rendering",
        "pinned7": "Locked opening",
        "bounded7": "Two buffers",
    },
    "speakturn": {
        "joint7": "Standard",
        "exit7": "Quiet tail",
        "upper7": "Upper face control",
    },
    "admit": {
        "joint7": "Matched control",
        "paced7": "Early slot",
        "pacedb7": "Conservative",
    },
    "reserveturn": {
        "joint7": "Normal timing",
        "shiftD": "Earlier slot",
        "reserveD": "Listening backup",
    },
    "carryturn": {"joint7": "Normal group", "shiftD": "Keep prediction"},
    "carryother": {"joint7": "Offset group", "shiftD": "Keep prediction"},
    "clockturn": {"joint7": "Normal boundary", "shiftD": "Idle checkpoint"},
    "clockother": {"joint7": "Offset control", "shiftD": "Offset checkpoint"},
    "stacked": {"joint7": "Normal servicing", "lean7": "Fewer copies"},
    "reserve": {"joint7": "Repeat control", "choose40": "Final guard"},
    "reserve2": {"joint7": "New timing control", "choose40": "New timing guard"},
    "warmturn": {"hot7": "Warm opening", "early7": "Warm with early slot"},
    "pageturn": {"demand7": "Host memory", "ahead7": "Prefetched"},
    "lookupturn": {"sealed7": "Read-only opening"},
}


def movie(root, job, file):
    if not re.fullmatch("[A-Za-z0-9-]+", file) or not re.fullmatch("[a-z0-9-]+", job):
        raise ValueError("Unexpected movie")
    path = root / job / (file + ".mp4")
    if not path.is_file() or path.stat().st_size < 512:
        raise FileNotFoundError(path)
    return "../" + job + "/" + path.name


def quality(folder, job):
    """Describe the full panel separately from the selected example."""
    from . import efficiency as ef

    source = folder / "evidence" / "phase4"
    if not (source / "screen_cases.csv").is_file() or job == "mouthmap":
        return None
    import pandas as pd

    if job in {
        "striplight",
        "harmonic",
        "bodyfill",
        "bodydose",
        "bodykeys",
        "bodytext",
        "bodyband",
    }:
        from . import isolate_report as ir

        if not (source / f"{job}_span.csv").is_file():
            return None

        def load(table):
            return pd.read_csv(source / (table + ".csv"))

        scores, mv = (
            ir.compare(load) if job == "striplight" else ir.harmonics(load, job)
        )
        arm = PANELS[job][2]
        steps = mv.loc[(job, arm), "norm"]
        old, changed = scores.loc["joint"], scores.loc[arm]
        return (
            f"Across 32 paired starts, shoulder displacement was {steps.loc[1]:.0%} of control at 40 ms "
            f"and {steps.loc[8]:.0%} at 320 ms. Missed samples near word endings changed from "
            f"{old.ending:.0f} to {changed.ending:.0f}. Look for doubled edges and sudden shifts at the shoulders."
        )

    data, cost = (pd.read_csv(source / f"screen_{k}.csv") for k in ("cases", "speed"))
    if job not in set(data.job):
        return None
    arm = PANELS[job][2]
    t = ef.summary(data, cost)
    w = t[t.job.eq(job)].set_index(["method", "stress"])
    z = ef.gains(data, job).set_index(["panel", "method"]).loc["technical", arm]
    a, b = (w.loc[(i, False)] for i in ("joint", arm))
    missed = []
    for field, label in (
        ("runtime", "runtime"),
        ("sync_ok", "sync"),
        ("speech", "speech"),
        ("motion", "motion"),
        ("appearance", "appearance"),
    ):
        if not w.loc[arm][field].all():
            missed.append(label)
    row = z.to_dict() | {"job": job, "method": arm}
    if (
        not ef.scale_gate(data, ef.gains(data, job), pd.DataFrame([row]))
        .iloc[0]
        .transfer_ok
    ):
        missed.append("scale")
    if job in ef.EDGES:
        from .episodes import edges

        gates = edges(pd.read_csv(source / "open_runs.csv"), job).loc[arm]
        if not gates.ending:
            missed.append("last word")
        if not gates.shorter:
            missed.append("pause length")
        if "specific" in gates and not gates["specific"]:
            missed.append("cue control")
    if not ef.image_ok(job, z):
        missed.append("detail")
    verdict = (
        "Outside limits for " + ", ".join(missed) if missed else "Short screen passed"
    )
    return (
        f"{verdict}. Across 32 starts, median block time was {a.p50:.0f} vs {b.p50:.0f} ms. "
        f"The median paired change in MUSIQ was {z.delta:+.2f}. This score measures technical image quality."
    )


def study(root, job, notes=None):
    label, base, candidate, names = PANELS[job]
    folder = PAIRS.get(job, job + "pair")
    data = rows(root / folder, "segments.jsonl", "pairs")
    tracks = rows(root / (job + "-sc"), "metrics.jsonl", "clips")
    idx = {(x["key"], x["shift"], x["method"]): x for x in tracks}
    shifts = (
        (4, 13, 20, 29)
        if job
        in (
            "mouthmap",
            "factor",
            "closing",
            "holdword",
            "solvergates",
            "tailgain",
            "cueread",
            "cuelast",
            "bodyfill",
            "bodydose",
            "bodykeys",
            "bodytext",
            "bodyband",
            "striplight",
            "harmonic",
            "gapcode",
        )
        else (0, 8, 16, 24)
    )
    if job == "cuefresh":
        from .depth import OFF_GRID

        shifts = OFF_GRID
    expected = {
        (f"case-{i}-{who}", s)
        for i in range(1, 5)
        for who in ("call07", "call02")
        for s in shifts
    }
    clips = []
    for entry in data:
        file = entry["name"]
        match = PAIR.fullmatch(file)
        if not match or entry["methods"] != [base, candidate]:
            raise ValueError("Wrong movie arms")
        key, rec, who, step = match.groups()
        shift = int(step)
        expected.remove((key, shift))
        seq = [idx[key, shift, m] for m in (base, candidate)]
        n = entry["ticks"]
        pts = time_grid(n, entry["offset"])
        pause = entry["pause"]
        if len(pts) != entry["frames"] or not all(
            x["noise_sha"] == seq[0]["noise_sha"]
            and len(x["gaps"]) == n
            and x["offset"] == entry["offset"]
            and x["pause"] == pause
            for x in seq
        ):
            raise ValueError("Misaligned traces")
        gaps = [
            [
                round(v * 100, 2) if v is not None and np.isfinite(v) else None
                for v in x["gaps"]
            ]
            for x in seq
        ]
        if not 0 < pause[0] < pause[1] < n / 25:
            raise ValueError("Unusable pause")
        clips.append(
            {
                "title": f"{PORTRAITS[who]} · Recording {rec} · Offset {shift}",
                "src": movie(root, folder, file),
                "ticks": n,
                "pts": pts,
                "labels": names,
                "series": gaps,
                "axis": "Opening / width (%) · raw frames",
                "span": pause,
                "points": [["Pause", pause[0]], ["Speech returns", pause[1]]],
                "meta": "Screened recording"
                if not entry["stress"]
                else "Stress recording",
                "zoom": f"{who}-{rec}-{shift}",
            }
        )
    if expected:
        raise ValueError("Truncated speech comparison")
    clips.sort(
        key=lambda x: (
            x["zoom"][0:6] != "call07",
            int(x["zoom"][7]),
            int(x["zoom"][9:]),
        )
    )
    return {
        "id": job,
        "label": label,
        "clips": clips,
        "note": notes
        or "Both views share the same audio, portrait and random draws. The shaded band marks a pause. The trace uses raw frames before encoding. Smiles also change lip separation.",
    }


def lighting(root, *, partial=False):
    clips = []
    for j, (who, seed) in CONFIRM.items():
        if partial and not (root / (j + "-color") / "complete.json").exists():
            continue
        spec = json.loads((root / j / "protocol.json").read_text())
        if not (
            spec["blocks"] == BLOCKS
            and spec["portraits"] == [who]
            and spec["seed"] == seed
            and spec["arms"] == list(PAIRED)
        ):
            raise ValueError("Unexpected long comparison")
        lines = rows(root / (j + "-color"), "color.jsonl", "rows")
        curves = []
        for arm in PAIRED:
            row = [r for r in lines if r["method"] == arm]
            if [x["i"] for x in row] != list(range(BLOCKS * 2)):
                raise ValueError("Incomplete skin measurements")
            curves.append([round(q["tail"], 2) for q in row[-TRAILING * 2 :]])
        n = TRAILING * 32
        clips.append(
            {
                "title": PORTRAITS[who]
                + (" · Repeat" if j == "tied" else " · Fresh seed"),
                "src": movie(root, j, "comparison"),
                "ticks": n,
                "pts": time_grid(n, 32 * (BLOCKS - TRAILING)),
                "labels": ["Lighting control", "History correction"],
                "axis": "Local color error",
                "series": curves,
                "points": [["Start", 0], ["Middle", 6.4], ["Last second", 11.8]],
                "meta": "Last 12.8 s of 307.2 s",
            }
        )
    if not clips:
        raise ValueError("No long panels")
    return {
        "id": "light",
        "label": "Color drift",
        "clips": clips,
        "note": "Look at both cheeks and the wall. The plot samples local color differences every 640 ms. Each view shows the end of the same five-minute replay. The correction can stay inactive.",
    }


def face_test(root, *, partial=False):
    from phase3.voice_clock import ENERGY, pause

    from .face_policy import TRIALS, arms
    from .face_score import ticks

    people = {**PORTRAITS, "call01": "Terrace", "call05": "Balloons"}
    treatments = {
        "upper": "Protected lower face",
        "newtint": "Protected lower face, new seed",
        "stable1": "Spatial threshold",
        "stable16": "Sustained tint",
    }
    clips = []
    for j in sorted(TRIALS, key=lambda study: study == "newtint"):
        portraits, n, _ = TRIALS[j]
        folder = root / (j + "-sc")
        if partial and not (folder / "complete.json").exists():
            continue
        scores = rows(folder, "trace.jsonl", "rows")
        reels = rows(folder, "movies.jsonl")
        if [q["key"] for q in reels] != list(portraits):
            raise ValueError("Wrong face review cohort")
        for q in reels:
            key = q["key"]
            start = q["start"]
            pts = time_grid(320, start)
            axis = [
                t for offset in range(start, start + 320, 64) for t in ticks(offset)
            ]
            if q["shown"] != len(pts) or not {t - start for t in axis} <= set(pts):
                raise ValueError("Changed visible timeline")
            curves = []
            for arm in arms(j):
                lines = [
                    s
                    for s in scores
                    if s["key"] == key
                    and s["panel"] == "coded"
                    and s["method"] == arm
                    and start <= s["tick"] < start + 320
                ]
                if [r["tick"] for r in lines] != axis:
                    raise ValueError("Missing decoded sample")
                curves.append([round(s["tail"], 2) for s in lines])
            novel = key in ("call01", "call05")
            clips.append(
                {
                    "title": people[key]
                    + (" · " + treatments[j] if j in treatments else "")
                    + (
                        " · New portrait"
                        if novel
                        else " · Return to speech"
                        if n == 24
                        else " · Final minute"
                    ),
                    "src": movie(root, j + "-sc", q["name"]),
                    "ticks": 320,
                    "pts": pts,
                    "labels": [
                        "Current color",
                        treatments.get(j, "Tracked color"),
                    ],
                    "axis": "Local color error",
                    "series": curves,
                    "seriesTicks": [t - start for t in axis],
                    "points": [
                        ["Quiet", 0],
                        ["Restart", (pause(n, ENERGY)[1] - start) / 25],
                        ["Quiet again", (503 - start) / 25],
                    ]
                    if n == 24
                    else [["Start", 0], ["Middle", 6.4], ["Last second", 11.8]],
                    "meta": f"{start / 25:.2f}–{(start + 320) / 25:.2f} s of {32 * n / 25:.2f} s",
                }
            )
    if not clips:
        return []
    return [
        {
            "id": "face",
            "label": "Color test",
            "clips": clips,
            "note": "Both views use the same generated motion. Watch the hairline and cheeks after H.264 compression. Lower curves mean less color change from the warm-up. A smaller change may also hide natural variation.",
        }
    ]


def detail(root, *, partial=False):
    clips = []
    for name in PORTRAITS:
        source = "live-" + name + ".webp"
        if not (root / "reconstruct" / source).exists():
            raise FileNotFoundError(source)
        clips.append(
            {
                "title": PORTRAITS[name],
                "src": "../reconstruct/" + source,
                "labels": ["Bicubic", "Bounded", "Codec fit", "Lanczos"],
                "tiles": [0, 2, 3, 1],
                "meta": "Native 512 input · No paired target",
            }
        )
    if not partial or (root / "lattice8" / "complete.json").exists():
        for k in ("box", "bicubic", "bilinear"):
            for q in (20, 30):
                for name in ("call07", "call02"):
                    source = f"{name}-{k}-{q}.webp"
                    if not (root / "lattice8" / source).exists():
                        raise FileNotFoundError(source)
                    clips.append(
                        {
                            "title": f"{PORTRAITS[name]} · {k.title()} · CRF {q}",
                            "src": "../lattice8/" + source,
                            "labels": [
                                "Bicubic",
                                "Box fit",
                                "Offset fit",
                                "Source",
                                "Lanczos",
                                "Codec fit",
                            ],
                            "tiles": [1, 4, 5, 0, 2, 3],
                            "meta": "Deliberate 640 to 512 reduction",
                        }
                    )
    return {
        "id": "detail",
        "label": "Fine detail",
        "clips": clips,
        "note": "Drag the line to compare the same frame. On native renders there is no matching 640 original. In the synthetic tests, Source is the aligned target. The offset fit is specific to the box grid.",
    }


CUT_PANELS = {
    **{
        item: (
            item + "view",
            ("Return at onset" if item == "cutreturn" else "Return in speech")
            if item in ("cutreturn", "cutbrake")
            else ("Onset code" if item == "cutcode" else "Mid-word code"),
            [
                "Restore",
                "First step",
                "Both joins" if item in ("cutreturn", "cutbrake") else "Motion code",
            ],
            "Sound stops at 320 ms. The right view retains the motion code outside the lips. Check the head and shoulders twice, when the sound stops and at the next window.",
        )
        for item in ("cutcode", "cutsteady", "cutreturn", "cutbrake")
    },
    "cutjump": (
        "cut",
        "Interruptions",
        ["Unchanged", "Restore", "Known cut"],
        "The audio stops at 320 ms. Only the third view knows the cut in advance. Compare motion after the cut. The time to generate a repair is excluded.",
    ),
    "cutmotion": (
        "motion",
        "After the cut",
        ["Unchanged", "Restore", "Half slope"],
        "At 320 ms the sound stops. The middle view restores the model and continues the encoder. The right view also carries half the motion difference into the next eight pictures. Check for a head jump and delayed mouth closure.",
    ),
    "cutlocal": (
        "local",
        "Mouth and head",
        ["Restore", "Half slope", "Spare lips"],
        "Sound stops at 320 ms. Compare the original repair at left with corrections applied everywhere (middle) and away from the lips (right). Watch the head at the cut and how quickly the lips relax.",
    ),
    "cutpath": (
        "path",
        "Smooth motion",
        ["Restore", "First step", "First five"],
        "Sound stops at 320 ms. Compare changing the first step with smoothing five steps away from the mouth. Check for motion that jumps later or smears detail.",
    ),
    "cutnew": (
        "repeat",
        "Onset repeat",
        ["Restore", "One rule", "By state"],
        "New noise at the same cut points. Speech stops at 320 ms. Check the face and shoulders as the head settles.",
    ),
    "cutmid": (
        "repeatmid",
        "Mid-speech repeat",
        ["Restore", "One rule", "By state"],
        "The same interruption during established speech. Watch the hair, shoulders and expression after the sound stops at 320 ms.",
    ),
    "cutlate": (
        "late",
        "Mid-speech cuts",
        ["Restore", "First step", "First five"],
        "Eight other portraits are already speaking before the sound stops at 320 ms. Check both the immediate response and the following half-second.",
    ),
}


def cut(root, job, *, readout=None):
    from .repair import ORDER, STUDIES
    from .tangent import LATE_JOBS

    tag, label, labels, note = CUT_PANELS[job]
    if readout == "planarwire-sc":
        tag = "shift" if job == "cutpath" else "shiftlate"
        label = "Combined at onset" if job == "cutpath" else "Combined mid-speech"
        labels = ["First step", "First five", "Step + position"]
        note = (
            "Sound stops at 320 ms. Each version retains the first eight pictures. "
            "Compare the movement after the cut and inspect the softest frame."
        )
    elif readout:
        tag = "pose" if job == "cutpath" else "poselate"
        label = "Head path at onset" if job == "cutpath" else "Head path mid-speech"
        labels = ["Restore", "Features", "Position"]
        note = (
            "Sound stops at 320 ms. Compare changing decoder features and correcting only "
            "the measured translation. Look at head motion, hair and detail around the eyes."
        )
    order = list(STUDIES.get(job, ORDER))
    people = {**PORTRAITS, "call01": "Terrace", "call05": "Balloons"}
    entries = rows(root / job, "trials.jsonl", "rows")
    clips = []
    for row in entries:
        key = row["key"]
        slot = row["phase"]
        if [x["method"] for x in row["methods"]] != order:
            raise ValueError("Unmatched interruption panel")
        file = f"{key}-{row['index']}-{slot}"
        offset = 48 if job in LATE_JOBS and slot == 16 else 32 - slot
        clips.append(
            {
                "title": f"{people[key[-6:]]} · Recording {key.split('-')[1]} · Cut {1 + row['index']} · Phase {slot}",
                "src": movie(root, readout or job + "-sc", file),
                "ticks": 32,
                "pts": time_grid(32, offset),
                "labels": labels,
                "meta": "Re-encoded replay",
                "points": [["Cut", 0.32], ["Next window", 0.64]],
            }
        )
    return {"id": tag, "label": label, "clips": clips, "note": note}


def turns(root, *, partial=False):
    clips = []
    for job, modes in SCHEDULE.items():
        phase = (
            18 if job in ("reserve2", "clockother", "carryother", "idleother") else 16
        )
        if partial and not (root / (job + "-sc") / "complete.json").exists():
            continue
        records = rows(root / job, "playback.jsonl")
        frames = rows(root / (job + "-sc"), "movies.jsonl", "clips")
        for name, title in NAMES.items():
            for mode, label in modes.items():
                (row,) = (
                    x
                    for x in records
                    if (x["name"], x["mode"], x["phase"]) == (name, mode, phase)
                )
                (score,) = (
                    x
                    for x in frames
                    if (x["name"], x["method"], x["phase"]) == (name, mode, phase)
                )
                stages = row["stages"]
                delay = row["delay_ms"]
                if not math.isclose(sum(stages.values()), delay, abs_tol=0.02):
                    raise ValueError("Different stage clock")
                start = row["marker_ms"] / 1000
                stop = start + delay / 1000
                bins = [
                    ["Voice", stages["voice"]],
                    ["Context", stages["context"] + stages["slot"]],
                    ["Render", stages["render"]],
                    ["Hold", stages["overhead"] + stages["hold"]],
                    ["Queue", stages["queue"] + stages["leading"]],
                ]
                clips.append(
                    {
                        "title": f"{title} · {label}",
                        "src": movie(root, job, f"{name}-{phase}-{mode}"),
                        "labels": [label],
                        "meta": f"VM replay · First sound {delay / 1000:.2f} s",
                        "points": [["Question ends", start], ["First sound", stop]],
                        "bins": [[k, round(v)] for k, v in bins],
                        "span": [start, stop],
                        "seconds": [
                            (p[3] + i * 960) / 24000
                            for p in row["packets"]
                            for i in range(p[1])
                        ][: score["frames"]],
                    }
                )
    clips.sort(key=lambda d: d["title"].split(" · ")[0])
    return {
        "id": "turn",
        "label": "Reply time",
        "clips": clips,
        "note": "Offset pairs use phase 18. Other clips use phase 16. These timings end at the first scheduled sound on a virtual receiver. A search acknowledgement can come before the answer. Phone timing is unmeasured.",
    }


def resolution(root, *, confirm=False):
    folder = "gridsample" if confirm else "widepair"
    cases = rows(root / folder, "segments.jsonl", "pairs")
    clips = []
    items = {
        (j, f"case-{c}-{k}", i)
        for j in (("confirm512", "confirm640") if confirm else ("wide6", "tile768"))
        for c in (range(1, 5) if confirm else [1])
        for k in ("call02", "call07")
        for i in ((3, 11, 19, 27) if confirm else (0, 8, 16, 24))
    }
    for r in cases:
        who = r["key"].rsplit("-", 1)[-1]
        label = r["job"]
        comparison = label == "tile768"
        items.remove((label, r["key"], r["shift"]))
        width = 512 if label == "confirm512" else 640
        n = r["ticks"]
        pts = time_grid(n, r["offset"])
        if not (
            len(pts) == r["frames"]
            and len(r["series"]) == 2
            and all(len(series) == n - 1 for series in r["series"])
            and r["name"] == f"{label}-{r['key']}-{r['shift']}"
        ):
            raise ValueError("Wrong duration or unpaired picture")
        tag = "Attention" if comparison else "Resolution"
        if confirm:
            tag = f"{width} vs 768 · Clip {r['key'][5]}"
        a, b = r["pause"]
        clips.append(
            {
                "title": f"{tag} · {PORTRAITS[who]} · Offset {r['shift']}",
                "src": movie(root, folder, r["name"]),
                "ticks": n,
                "pts": pts,
                "span": [a, b],
                "points": [["Pause", a], ["Speech returns", b]],
                "labels": ["Default", "cuDNN"]
                if comparison
                else [f"{width} × {width * 3 // 4}", "768 × 576"],
                "axis": "Absolute luma difference per frame",
                "series": r["series"],
                "seriesTicks": list(range(1, n)),
                "meta": "Matched 768 grid"
                if comparison
                else f"{width} enlarged to 768",
            }
        )
    if items:
        raise ValueError("Missing resolution comparison")
    return {
        "id": "sizes" if confirm else "resolution",
        "label": "Size check" if confirm else "768 pixels",
        "clips": clips,
        "note": "Four recordings, two portraits and new timings. Look for detail that survives movement and changes in how the mouth closes. Different grids change the starting noise."
        if confirm
        else "Resolution compares two renders of the same speech. The pose can change with the grid. Attention keeps the 768 grid and initial noise fixed. Each pair is encoded together for review.",
    }


def long_pause(root, job):
    items = rows(root / job, "clips.jsonl", "clips")
    labels = {
        "nearRest": "Continuous",
        "pulse": "Single",
        "dwell": "Extended",
        "taper": "Half strength",
        "period": "Periodic",
    }
    allowed = labels if job == "pulseview" else {"nearRest": "Continuous"}
    todo = {(k, name) for k in ("call02", "call07") for name in allowed}
    clips = []
    for r in items:
        who, name = r["key"], r["method"]
        todo.remove((who, name))
        if (
            len(r["series"]) != 2
            or any(len(a) != 384 for a in r["series"])
            or r["title"] != who + "-" + name.lower()
        ):
            raise ValueError("Different late or restart window")
        ticks = list(range(0, 1536, 4))
        clips.append(
            {
                "title": PORTRAITS[who] + " · " + labels[name],
                "src": movie(root, job, r["title"]),
                "ticks": 1536,
                "pts": ticks,
                "span": [23.04, 56.32],
                "points": [
                    ["Pause window", 5.12],
                    ["Late pause", 23.04],
                    ["Restart window", 56.32],
                ],
                "labels": ["No intervention", labels[name]],
                "axis": "Mirrored lip separation / mouth width",
                "series": r["series"],
                "seriesTicks": ticks,
                "meta": "Every fourth frame · Silent",
            }
        )
    if todo:
        raise ValueError("Missing quiet branch")
    return {
        "id": "idle",
        "label": "Long pause",
        "clips": clips,
        "note": "Only the saved samples are available, 6.25 per second. Check mouth, gaze and head motion in the shaded late pause, then watch speech return. There is no audio in these clips. Sampling limits judgments of smoothness.",
    }


def transfer(root, source="transfer10"):
    from phase3.voice_clock import ENERGY, pause

    from .trajectory import REPEAT, STUDIES

    repeat = source == REPEAT
    feedback = source in ("quiet10", REPEAT)
    arms = STUDIES[source]
    display = source + "-view"
    people = {**PORTRAITS, "call01": "Terrace", "call05": "Balloons"}
    movies = rows(root / display, "movies.jsonl", "clips")
    samples = rows(root / (source + "-sc"), "tracks.jsonl", "frames")
    clips = []
    if sorted(x["key"] for x in movies) != sorted(people):
        raise ValueError("Unexpected roster")
    for q in movies:
        name = q["key"]
        start = q["start"]
        pts = time_grid(320, start)
        if start != 192 or q["shown"] != len(pts):
            raise ValueError("Mismatched comparison window")
        signal = []
        for label in arms:
            trace = [
                r
                for r in samples
                if r["key"] == name and r["method"] == label and 6 <= r["i"] < 16
            ]
            if [r["i"] * 32 + r["j"] for r in trace] != list(range(192, 512)):
                raise ValueError("Missing pose observations")
            signal.append(
                [
                    round(100 * s["gap"], 2) if s["gap"] is not None else None
                    for s in trace
                ]
                if feedback
                else [round(s["light"], 3) for s in trace]
            )
        clips.append(
            {
                "title": people[name]
                + (
                    " · Mouth control"
                    if feedback
                    else " · Phase study"
                    if name in ("call02", "call07")
                    else " · Transfer"
                ),
                "src": movie(root, display, name + "-coded"),
                "ticks": 320,
                "pts": pts,
                "labels": ["Original", "Movement", "Aperture"]
                if feedback
                else ["Original", "Aligned", "Shifted control"],
                "axis": "Lip gap · % of width"
                if feedback
                else "Mean brightness change",
                "series": signal,
                "points": [
                    ["Quiet", 0],
                    ["Resume", (pause(24, ENERGY)[1] - start) / 25],
                    ["Quiet again", (503 - start) / 25],
                ],
                "span": [0, (pause(24, ENERGY)[1] - start) / 25],
                "meta": "12.8 s · Fixed audio",
            }
        )
    return {
        "id": "restagain" if repeat else "rest" if feedback else "travel",
        "label": "New noise"
        if repeat
        else "Mouth motion"
        if feedback
        else "Ten portraits",
        "clips": clips,
        "note": (
            ("The same ten portraits, starting with fresh noise. " if repeat else "")
            + "The same pause starts before the clip. The middle view reacts to a change in lip opening, the right view to its size alone. Look for a false speaking motion, loss of facial expression, or a late restart."
        )
        if feedback
        else "Watch the eyes, head and shoulders through the shaded silent interval. The middle view uses the portrait to guide the initial noise. The right view shifts that guidance by half a frame width and height. All three have independent motion.",
    }


def quarter_samples(root, *, crossed=False, extra=None):
    from .provisional_view import EXTRA, gather, presentation

    viewer = extra or ("crossview" if crossed else "qview")
    expected, groups, labels = presentation(crossed, extra)
    people = {**PORTRAITS, "call01": "Terrace", "call05": "Balloons"}

    def measurements(job, method):
        return {
            (r["key"], r["shift"]): r
            for r in rows(root / (job + "-sc"), "metrics.jsonl", "clips")
            if r["method"] == method
        }

    clocks = gather(groups, expected, measurements)
    clips = []
    for r in rows(root / viewer, "movies.jsonl", "clips"):
        k = (r["key"], r["shift"])
        expected.remove(k)
        rec, who = r["key"].split("-")[1:]
        data = [x[k][1] for x in clocks]
        pause = data[0]["pause"]
        pts = time_grid(r["ticks"], data[0]["offset"])
        if (
            len(pts) != r["shown"]
            or r["digests"] != [a["digest"] for a in data]
            or not all(
                a["noise_sha"] == data[0]["noise_sha"]
                and a["pause"] == pause
                and a["offset"] == data[0]["offset"]
                and len(a["gaps"]) == r["ticks"]
                for a in data
            )
        ):
            raise ValueError("Mismatched quarter samples")
        series = [
            [
                None if g is None or not np.isfinite(g) else round(100 * g, 2)
                for g in a["gaps"]
            ]
            for a in data
        ]
        clips.append(
            {
                "title": f"{people[who]} · Recording {rec} · Offset {k[1]}",
                "src": movie(root, viewer, r["name"]),
                "ticks": r["ticks"],
                "pts": pts,
                "labels": labels,
                "axis": "Lip gap · % of width",
                "series": series,
                "points": [["Pause", pause[0]], ["Resume", pause[1]]],
                "span": pause,
                "meta": "Stress recording"
                if data[0]["stress"]
                else "Screened recording",
            }
        )
    if expected:
        raise ValueError("Partial preview study")
    if extra is not None:
        slug, label, note = EXTRA[extra]
        return {"id": slug, "label": label, "clips": clips, "note": note}
    if crossed:
        clips.sort(
            key=lambda x: (
                x["title"].startswith(("Brick room", "Studio desk")),
                x["title"],
            )
        )
        return {
            "id": "crossed",
            "label": "Four recordings",
            "clips": clips,
            "note": "Each row uses the same short recording, seed and portrait. Check the shoulders and the last syllable before the pause. The first recording passed screening. Three have timing or visibility warnings. The chart uses mouth landmarks before encoding.",
        }
    return {
        "id": "preview",
        "label": "Shorter windows",
        "clips": clips,
        "note": "The second and third renders both commit eight pictures at a time. Only the third re-estimates the motion ahead. Compare the first word, the pause and the shoulders. Playback here is synchronized to the recording, so render time is excluded.",
    }


def continuous(root, comparison, source="rollgate"):
    from phase3.voice_clock import ENERGY, pause

    from .lineup import SOURCES
    from .repeated import MODES

    display = "lineup" if comparison else source + "-view"
    sides = SOURCES if comparison else tuple((source, m) for m in MODES)
    names = {**PORTRAITS, "call01": "Terrace", "call05": "Balloons"}
    headers = (
        ["4 steps", "2 steps", "Split"]
        if comparison
        else ["Split", "Exit", "Guard", "Displaced"]
    )
    movies = rows(root / display, "movies.jsonl", "clips")
    if sorted(r["key"] for r in movies) != sorted(names):
        raise ValueError("Unmatched controls")
    tables = {}
    for src, _ in sides:
        if src in tables:
            continue
        tables[src] = {
            (r["key"], r["method"], r["i"] * 32 + r["j"]): (
                None if r["gap"] is None else round(100 * r["gap"], 2)
            )
            for r in rows(root / (src + "-sc"), "tracks.jsonl", "frames")
        }
    clips = []
    start, ticks = (0, 768) if comparison else (192, 320)
    a, b = pause(24, ENERGY)
    left, right = max(a - start, 0) / 25, (b - start) / 25
    pts = time_grid(ticks, start)
    for r in sorted(movies, key=lambda x: (x["key"] != "call07", x["key"])):
        key = r["key"]
        if r["start"] != start or r["shown"] != len(pts):
            raise ValueError("Inconsistent presentation time")
        trace = [
            [tables[s][key, m, t] for t in range(start, start + ticks)]
            for s, m in sides
        ]
        clips.append(
            {
                "title": names[key],
                "src": movie(root, display, key + "-coded"),
                "ticks": ticks,
                "pts": pts,
                "labels": headers,
                "axis": "Lip gap · % of width",
                "series": trace,
                "points": [
                    ["Quiet", left],
                    ["Resume", right],
                    ["Quiet again", (503 - start) / 25],
                ],
                "span": [left, right],
                "meta": f"{ticks / 25:g} s · Same input",
            }
        )
    return {
        "id": "lineup"
        if comparison
        else ("exit" if source == "rollgate" else "replica"),
        "label": "Three-way replay"
        if comparison
        else (
            "Quiet intervals"
            if source == "rollgate"
            else "Quiet intervals · Second seed"
        ),
        "clips": clips,
        "note": (
            "Compare the four-step worker, its two-step adapter and the split renderer on repeated audio with an inserted pause. All start from the same portrait and seed. The chart measures mouth opening before encoding. Watch the shaded pause and the first words after it."
            if comparison
            else "Watch for a frozen face or a lost syllable around the restart. The last view moves the guard above the mouth. The chart shows raw mouth opening. The pictures have gone through the video codec."
        ),
    }


def build(root, *, partial=False, evidence=None):
    studies = []
    for comparison in (True, False):
        needs = (
            ("lineup", "lineage2-sc", "lineage4-sc", "rollgate-sc")
            if comparison
            else ("rollgate-view", "rollgate-sc")
        )
        if not partial or all((root / job / "complete.json").exists() for job in needs):
            studies.append(continuous(root, comparison))
    if not partial or all(
        (root / job / "complete.json").exists()
        for job in ("guardseed-sc", "guardseed-view")
    ):
        studies.append(continuous(root, False, "guardseed"))
    if not partial or all(
        (root / job / "complete.json").exists()
        for job in ("qview", "qreach-sc", "qstale-sc", "cuelast-sc")
    ):
        studies.append(quarter_samples(root))
    from .provisional_view import EXTRA, presentation

    for name in EXTRA:
        wide = name == "gridview"
        _, groups, _ = presentation(wide, name)
        needs = [name] + [job + "-sc" for group in groups for job, _ in group]
        if not partial or all((root / j / "complete.json").is_file() for j in needs):
            studies.append(quarter_samples(root, crossed=wide, extra=name))
    if not partial or (root / "crossview" / "complete.json").is_file():
        studies.append(quarter_samples(root, crossed=True))
    if not partial or all(
        (root / ("transfer10-" + s) / "complete.json").is_file() for s in ("view", "sc")
    ):
        studies.append(transfer(root))
    if not partial or all(
        (root / ("quiet10-" + s) / "complete.json").is_file() for s in ("view", "sc")
    ):
        studies.append(transfer(root, "quiet10"))
    if not partial or all(
        (root / ("restseed-" + s) / "complete.json").is_file() for s in ("view", "sc")
    ):
        studies.append(transfer(root, "restseed"))
    for job in PANELS:
        path = root / PAIRS.get(job, job + "pair")
        if partial and not (path / "complete.json").exists():
            continue
        s = study(root, job, quality(evidence or Path(__file__).parents[1], job))
        studies.append(s)
    studies += [
        *face_test(root, partial=partial),
        lighting(root, partial=partial),
        detail(root, partial=partial),
        turns(root, partial=partial),
    ]
    if not partial or (root / "pulseview" / "complete.json").exists():
        studies.append(long_pause(root, "pulseview"))
    elif (root / "aimview" / "complete.json").exists():
        studies.append(long_pause(root, "aimview"))
    if not partial or (root / "widepair" / "complete.json").exists():
        studies.append(resolution(root))
    if not partial or (root / "gridsample" / "complete.json").exists():
        studies.append(resolution(root, confirm=True))
    for job in CUT_PANELS:
        if not partial or (root / (job + "-sc") / "complete.json").exists():
            studies.append(cut(root, job))
    for folder in ("pathwire-sc", "planarwire-sc"):
        if not partial or (root / folder / "complete.json").exists():
            studies.extend(
                cut(root, job, readout=folder) for job in ("cutpath", "cutlate")
            )
    if not studies or len({x["id"] for x in studies}) != len(studies):
        raise ValueError("Ambiguous selection")
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    brand = (
        Path(__file__).resolve().parents[3] / "docs/assets/chert-logo.png"
    ).read_bytes()
    serialized = json.dumps(studies, allow_nan=False, ensure_ascii=True).replace(
        "<", "\\u003c"
    )
    content = html.replace("%%BRAND%%", base64.b64encode(brand).decode()).replace(
        "%%STUDIES%%", serialized
    )
    dest = root / TARGET
    dest.mkdir(exist_ok=True)
    (dest / "index.html").write_text(content, encoding="utf8")
    return {s["id"]: len(s["clips"]) for s in studies}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    print(build(args.root, partial=args.partial))
