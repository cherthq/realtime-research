"""Plot the gap and its changes separately. No recordings or waveform are needed."""

import pandas as pd

from phase3.records.common import cohort

from .figure import INK, NOTE, SUB, A, B, line, text
from .rhythm import MOTION, base
from .studies import ARMS

WIDTH = 1260
HEIGHT = 660


def row(x, y, w, proportion, color):
    if not 0 <= proportion <= 1:
        raise ValueError("Bar is out of range")
    return (
        f'<rect x="{x}" y="{y - 9}" width="{w}" height="12" rx="2" fill="#eaf0f5"/>'
        f'<rect x="{x}" y="{y - 9}" width="{w * proportion:.2f}" height="12" rx="2" fill="{color}"/>'
    )


def measure(source, window):
    table = source[
        (source.job == base.JOB) & (source.method == "fixed") & (source.panel == "raw")
    ]
    cohort(table, key=base.PEOPLE)
    if set(table[table.crossings.gt(0) & table.ratio.ge(0.1)].key) != set(MOTION):
        raise ValueError("Different portraits")
    trials = window[(window.job == "holdword") & window.threshold.eq(0.08)]
    cohort(
        trials,
        key=[f"case-{k}-call{p}" for p in ("02", "07") for k in range(1, 5)],
        shift=(4, 13, 20, 29),
        method=ARMS["holdword"],
    )
    scores = trials.groupby("method")[
        ["quiet_n", "false_open", "long_ms", "active_n", "suppressed"]
    ].sum()
    if any(
        scores[k].nunique() != 1 or scores[k].min() <= 0
        for k in ("quiet_n", "active_n")
    ):
        raise ValueError("Unpaired denominators")
    return table.sort_values("key"), scores


def render(table, scores):
    v = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">Mouth motion during silence and around a pause</title>',
        '<desc id="desc">A wide but steady opening can be a smile. Auditing a quiet-prompt intervention also requires checking words before it.</desc>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric: tabular-nums">',
        text(34, 42, "An open mouth can be still", 30, INK, weight=700),
        text(
            34,
            74,
            "Two tests on the frozen 512 × 384 renderer. Each column uses the same inputs across conditions.",
            18,
            SUB,
        ),
        line(34, 97, 1226, 97),
        line(619, 116, 619, 566),
        text(34, 137, "A · Long listening pause", 21, INK, weight=700),
        text(34, 165, "10 portraits · 112 silent frames per portrait", 16, SUB),
        text(34, 208, "Portrait", 15, SUB, weight=700),
        text(151, 208, "Open frames", 15, SUB, weight=700),
        text(369, 208, "Motion vs speech", 15, SUB, weight=700),
    ]
    for i, r in enumerate(table.itertuples()):
        y = 240 + 31 * i
        v.extend(
            [
                text(34, y, r.key[-2:], 17, INK, weight=600),
                row(151, y, 130, r.opens / 112, A),
                text(322, y, r.opens, 16, A, anchor="end"),
                row(369, y, 139, r.ratio / 0.40, B),
                text(576, y, f"{r.ratio:.1%}", 16, B, anchor="end"),
            ]
        )
    v.extend(
        [
            text(
                34,
                556,
                "Portrait 10 stays open. Portrait 08 moves much more.",
                17,
                INK,
                weight=600,
            ),
            text(657, 137, "B · Between words", 21, INK, weight=700),
            text(657, 165, "4 recordings × 2 portraits × 4 launch offsets", 16, SUB),
            text(657, 208, "Condition", 15, SUB, weight=700),
            text(943, 208, "Open frames", 15, SUB, anchor="end", weight=700),
            text(1070, 208, "Sustained", 15, SUB, anchor="end", weight=700),
            text(1222, 208, "Misses", 15, SUB, anchor="end", weight=700),
        ]
    )
    labels = {
        "joint": "Normal",
        "cueLip": "Mouth cue",
        "holdStart": "Protect onset",
        "holdAbove": "Above the lips",
        "wholeRest": "Full quiet window",
    }
    for i, (key, label) in enumerate(labels.items()):
        y = 248 + 48 * i
        a = scores.loc[key]
        v.extend(
            [
                line(657, y + 14, 1222, y + 14),
                text(657, y, label, 17, INK, weight=600 if i < 2 else 400),
                text(943, y, a.false_open, 18, A, anchor="end", weight=600),
                text(1070, y, f"{a.long_ms / 1000:.2f} s", 18, INK, anchor="end"),
                text(
                    1222,
                    y,
                    a.suppressed,
                    18,
                    NOTE if a.suppressed > scores.loc["joint", "suppressed"] else B,
                    anchor="end",
                    weight=600,
                ),
            ]
        )
    sample = scores.loc["joint"]
    v.extend(
        [
            text(
                657,
                490,
                f"Open frames are counted against {sample.quiet_n} closed-mouth frames.",
                16,
                SUB,
            ),
            text(
                657, 518, "Sustained counts time in runs of 160 ms or longer.", 16, SUB
            ),
            text(
                657,
                546,
                f"Misses are closed lips on {sample.active_n} expected openings before pauses.",
                16,
                SUB,
            ),
            line(34, 582, 1226, 582),
            text(
                34,
                610,
                "Open means a gap above 8% of mouth width. Motion compares 2–7 Hz lip movement in quiet and spoken intervals.",
                16,
                SUB,
            ),
            text(
                34,
                638,
                "These are automatic measurements. The same utterances recur across several tests. We did not collect listener ratings.",
                16,
                NOTE,
            ),
            "</g></svg>",
        ]
    )
    return "\n".join(v) + "\n"


def draw(root):
    return render(
        *measure(
            pd.read_csv(root / "rest_rhythm.csv"), pd.read_csv(root / "open_runs.csv")
        )
    )


def closure(root):
    """Show which sources dominate the pause result and the final-word tradeoff."""
    from .episodes import TH, pixels, sensitivity

    runs = pd.read_csv(root / "open_runs.csv")
    words = pd.read_csv(root / "tail_words.csv")
    misses = sensitivity(runs, words)
    coded = (
        pixels(pd.read_csv(root / "pause_pixels.csv"), runs)
        .set_index("panel")
        .loc["unflipped"]
    )
    panel = runs.query("job == 'tailgain'").copy()
    panel["recording"] = panel.key.str[5].astype(int)
    main = panel[panel.threshold.eq(TH)]
    times = main.groupby(["recording", "method"]).long_ms.sum().unstack() / 1000
    by_level = panel.groupby(["threshold", "method"]).long_ms.sum().unstack() / 1000
    total = times.sum()
    if (total < 0).any() or total.joint <= 0:
        raise ValueError("Expected sustained openings in the control")
    diff = 100 * (1 - total.tailRamp / total.joint)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="680" viewBox="0 0 1160 680" role="img" aria-labelledby="title desc">',
        '<title id="title">Does the mouth close without losing the last word?</title>',
        f'<desc id="desc">Sustained false openings dropped from {total.joint:.2f} to {total.tailRamp:.2f} seconds. The ramp misses {misses.loc[TH].tailRamp} active observations against {misses.loc[TH].joint} on control.</desc>',
        '<rect width="1160" height="680" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        text(
            34,
            37,
            "CHERTAVATAR     /     PAUSE TEST     ·     FOUR RECORDINGS BEFORE ENCODING",
            14,
            B,
            weight=700,
        ),
        text(
            34, 81, "Does the mouth close without losing the last word?", 31, weight=700
        ),
        text(
            34,
            116,
            f"The cue cut sustained false openings by {diff:.1f}%. The last word lost some visible articulation.",
            19,
            SUB,
        ),
        line(34, 140, 1126, 140),
        text(34, 175, "Seconds open during silence", 21, weight=700),
        text(
            34,
            202,
            "Only continuous events ≥160 ms. Eight starts per recording.",
            16,
            SUB,
        ),
        text(676, 175, "Misses just before the pause", 21, weight=700),
        text(
            676,
            202,
            f"Same {len(words)} visible, active samples at each cutoff.",
            16,
            SUB,
        ),
        line(644, 164, 644, 522),
    ]
    for i, (label, color) in enumerate([("Control", A), ("Closing cue", B)]):
        for x in (34, 676):
            s = x + 135 * i
            parts += [
                line(s, 239, s + 26, 239, color, 7),
                text(s + 35, 244, label, 16, color, weight=700),
            ]
    for i, (recording, case) in enumerate(times.iterrows()):
        y = 292 + i * 59
        parts += [text(34, y + 5, f"Audio {recording}", 17)]
        for j, (name, color) in enumerate([("joint", A), ("tailRamp", B)]):
            t = y - 10 + j * 20
            value = case[name]
            right = 128 + 380 * value / times.joint.max()
            parts += [
                line(128, t, right, t, color, 11),
                text(right + 10, t + 5, f"{value:.2f} s", 15, color),
            ]
    parts += [
        line(34, 509, 609, 509),
        text(
            34,
            543,
            f"Total     {total.joint:.2f} s   →   {total.tailRamp:.2f} s    at the preset cutoff of {TH:.3f}",
            18,
            weight=600,
        ),
    ]
    for j, (label, x) in enumerate(
        [("Cutoff", 676), ("Control", 905), ("Cue", 1004), ("Extra", 1112)]
    ):
        parts.append(text(x, 279, label, 15, SUB, "end" if j else "start", 600))
    for i, (threshold, counts) in enumerate(misses.iterrows()):
        y = 310 + i * 33
        chosen = threshold == TH
        if chosen:
            parts.append(
                f'<rect x="664" y="{y - 22}" width="462" height="30" fill="#fcf1e8" rx="5"/>'
            )
        parts += [
            text(
                676,
                y,
                f"{threshold:.3f}" + ("   preset" if chosen else ""),
                17,
                NOTE if chosen else INK,
                weight=700 if chosen else 400,
            ),
            text(905, y, counts.joint, 17, A, "end", 600),
            text(1004, y, counts.tailRamp, 17, B, "end", 600),
            text(
                1112,
                y,
                f"{counts.tailRamp - counts.joint:+d}"
                if counts.tailRamp != counts.joint
                else "0",
                17,
                NOTE if counts.tailRamp > counts.joint else SUB,
                "end",
                600,
            ),
        ]
    parts += [
        line(34, 563, 1126, 563),
        text(
            34,
            590,
            f"Sustained time fell at {int(by_level.tailRamp.lt(by_level.joint).sum())} of {len(by_level)} tested cutoffs. A miss is a small measured mouth gap during visible speech, never an audio edit.",
            16,
            SUB,
        ),
        text(
            34,
            613,
            "Two portraits × four start positions per recording. Repeated starts share the same speech.",
            15,
            SUB,
        ),
        '<rect x="26" y="630" width="1108" height="40" fill="#f0f5fa" rx="6"/>',
        text(
            40,
            656,
            f"After encoding, sustained openings fell from {coded.base_ms / 1000:.2f} s to {coded.test_ms / 1000:.2f} s. Lip speed across the whole pause stayed at {coded.pause_gap:.1%} of control.",
            17,
            B,
            weight=600,
        ),
        "</g></svg>",
    ]
    return "\n".join(parts) + "\n"


def history(root):
    """Plot time from the same audible landmark in both seed groups."""
    import math

    from .resumption import JOBS, WINDOW, timecourse

    t = pd.read_csv(root / "rest_paths.csv")
    curves, halves = timecourse(t)
    upper = math.ceil(100 * curves[["generation", "decoder"]].max().max()) or 1
    box = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="615" viewBox="0 0 1160 615" role="img" aria-labelledby="title desc">',
        '<title id="title">How does a listening cue change the next word?</title>',
        '<desc id="desc">Swap just the past used for motion generation or just the overlap used by the decoder. Larger differences mean the path changes the mouth more.</desc>',
        '<rect width="1160" height="615" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        text(
            34, 37, "CHERTAVATAR     /     SWITCHING BACK TO SPEECH", 14, B, weight=700
        ),
        text(34, 81, "How does a listening cue change the next word?", 31, weight=700),
        text(
            34,
            116,
            "Swap one part of the visual history at a time. A larger change in lip opening means that path had more influence.",
            18,
            SUB,
        ),
        line(34, 139, 1126, 139),
        text(34, 173, "Change in lip opening • % of mouth width", 17, weight=600),
        line(626, 167, 655, 167, A, 4),
        text(664, 173, "Generation history", 16, A, weight=600),
        line(887, 167, 916, 167, B, 4),
        text(925, 173, "Decoder history", 16, B, weight=600),
    ]
    for col, (job, label) in enumerate(
        zip(JOBS, ("Original starts", "New random seeds"), strict=True)
    ):
        grid = curves[curves.job.eq(job)].set_index("sample")
        cell = halves[(halves.job == job) & (halves.window == "all")].iloc[0]
        n = len(t[(t.job == job) & t.changed]) // WINDOW
        left = 69 + col * 570
        box.extend(
            [
                text(left - 35, 216, label, 21, weight=700),
                text(left + 480, 216, f"{n} of 40 restarts changed", 16, SUB, "end"),
            ]
        )
        for y in range(5):
            y0 = 432 - y * 47
            box.extend(
                [
                    line(left, y0, left + 480, y0),
                    text(left - 10, y0 + 5, f"{upper * y / 4:g}", 14, SUB, "end"),
                ]
            )
        for j in [0, 4, 8, 13]:
            x = left + 480 * j / (WINDOW - 1)
            box.append(text(x, 456, str(40 * j), 14, SUB, "middle"))
        for name, color in (("generation", A), ("decoder", B)):
            coords = [
                (
                    left + 480 * j / (WINDOW - 1),
                    432 - (grid.loc[j, name] * 100 / upper) * 188,
                )
                for j in range(WINDOW)
            ]
            path = "M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in coords)
            box.append(
                f'<path d="{path}" stroke="{color}" stroke-width="3.5" stroke-linejoin="round" fill="none"/>'
            )
            box.extend(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.6" fill="{color}"/>'
                for x, y in coords
            )
        box.extend(
            [
                text(
                    left + 240, 480, "Time from speech restart (ms)", 15, SUB, "middle"
                ),
                text(
                    left - 35,
                    518,
                    f"Generation had more effect in {int(cell.wins)} of {int(cell.portraits)} portraits.",
                    18,
                    A,
                    weight=700,
                ),
            ]
        )
    box.extend(
        [
            line(34, 540, 1126, 540),
            text(
                34,
                568,
                "Lines show the median effect per portrait at each sample. Each comparison uses both directions of the swap.",
                16,
                SUB,
            ),
            text(
                34,
                593,
                "The portrait counts use RMS over all 14 samples. Only changed histories enter the curves. Both groups reuse the same speech.",
                16,
                SUB,
            ),
            "</g></svg>",
        ]
    )
    return "\n".join(box) + "\n"


def transfer(root):
    """Show the paired duration and the cost hidden by aggregating the offsets."""
    from .general_report import DEVELOPMENT, SEED

    df = pd.read_csv(root / "portrait_turns.csv")
    df = df.assign(person=df.key.str[-6:])
    df = df[~df.person.isin(DEVELOPMENT)]
    readings = df.groupby(["person", "method"]).duration80.sum().unstack()
    method = "tailRamp"
    control = "joint"
    names = ["call" + str(i).zfill(2) for i in (1, 3, 4, 5, 6, 8, 9, 10)]
    if (
        list(readings.index) != names
        or not df.groupby(["person", "method"]).size().eq(8).all()
        or (readings[method] > readings[control]).any()
    ):
        raise ValueError("Mismatched mouth duration panel")
    a, b, c = readings[[control, method, "aboveRamp"]].sum() / 1000
    times = df.groupby(["job", "method"])[
        ["available", "first_n", "first80", "duration80"]
    ].sum()
    if not times.available.eq(28160).all() or set(
        times.index.get_level_values("job")
    ) != set(SEED):
        raise ValueError("Need both transfer grids")
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1190 650" width="1190" height="650" role="img" aria-labelledby="title desc">',
        '<title id="title">A local attention cue reduces sustained mouth opening but misses some speech</title>',
        f'<desc id="desc">In eight portraits the time classified open during silence falls from {a:.2f} to {b:.2f} seconds. Speech misses move in opposite directions on the two tests.</desc>',
        '<rect width="1190" height="650" fill="white"/>',
        '<g font-family="Inter, Segoe UI, sans-serif">',
        text(45, 50, "Mouth movement during silence and speech", 28, INK, weight=700),
        text(
            45,
            83,
            "Eight transfer portraits   /   Four recordings   /   Two sets of start times   /   24 FPS display",
            17,
            SUB,
        ),
        line(45, 109, 1145, 109),
        text(45, 150, "A    Open during silence", 20, INK, weight=700),
        text(745, 150, "B    Missed speech at the start", 20, INK, weight=700),
        line(710, 130, 710, 536),
    ]
    for j, field in enumerate([("Original", A), ("Local cue", B)]):
        label, color = field
        start = 53 + 144 * j
        xml += [
            line(start, 182, start + 25, 182, color, 6),
            text(start + 35, 187, label, 16, color, weight=600),
        ]
    xml += [text(584, 187, "Seconds", 15, SUB, anchor="middle")]
    for n in range(5):
        x = 135 + n * 95
        xml += [line(x, 206, x, 512), text(x, 537, str(n), 16, SUB, anchor="middle")]
    for i, name in enumerate(names):
        y = 221 + i * 39
        xml.append(text(58, y + 6, "ID " + name[-2:], 16, SUB))
        for j, k in enumerate((control, method)):
            z = readings.at[name, k] / 1000
            color = A if not j else B
            yy = y + 7 * (2 * j - 1)
            if z > 0:
                xml.append(
                    f'<rect x="135" y="{yy - 4}" width="{95 * z:.2f}" height="8" fill="{color}" rx="2"/>'
                )
            else:
                xml.append(f'<circle cx="135" cy="{yy}" r="2.3" fill="{color}"/>')
            xml.append(
                text(
                    579 + 77 * j,
                    y + 6,
                    f"{z:.2f}",
                    16,
                    color,
                    anchor="middle",
                    weight=600,
                )
            )
    for j, job in enumerate(SEED):
        k = times.loc[job]
        x, y = 745, 180 + 139 * j
        base, k2 = k.loc[control], k.loc[method]
        xml += [
            text(
                x,
                y + 11,
                f"{'First' if not j else 'Second'} test   ·   {base.first_n:.0f} active samples",
                16,
                SUB,
            ),
            text(x, y + 61, f"{base.first80:.0f}", 34, A, weight=700),
            text(x + 67, y + 59, "→", 28, SUB),
            text(x + 122, y + 61, f"{k2.first80:.0f}", 34, B, weight=700),
            text(
                x + 204,
                y + 58,
                f"{k2.first80 - base.first80:+.0f} misses",
                18,
                NOTE if k2.first80 > base.first80 else B,
                weight=600,
            ),
            text(
                x,
                y + 96,
                f"Quiet openings   {base.duration80 / 1000:.2f} s  →  {k2.duration80 / 1000:.2f} s",
                16,
                SUB,
            ),
            line(x, y + 116, 1145, y + 116),
        ]
    xml += [
        text(745, 472, "Pooling hides the extra misses.", 18, INK, weight=700),
        text(745, 500, "The cue reduced long openings in five", 16, SUB),
        text(745, 524, "portraits. The other three tied.", 16, SUB),
        line(45, 563, 1145, 563),
        text(
            45,
            599,
            f"{a:.2f} → {b:.2f} seconds open across 56.32 s of eligible silence. A displaced cue gave {c:.2f} s.",
            18,
            INK,
            weight=600,
        ),
        text(
            45,
            627,
            "A run must last at least 160 ms. Lip gap above 8% of mouth width is a proxy for opening. Speech can require closed lips.",
            16,
            SUB,
        ),
        "</g></svg>",
    ]
    return "\n".join(xml) + "\n"
