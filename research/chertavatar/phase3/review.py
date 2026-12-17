"""Build a local review next to private media. No web server or network calls."""

import argparse
import json
import re
from pathlib import Path

from . import media_clock
from .program import CLIPS

# Section, job, visible name, method pair and chart labels.
STUDIES = {
    "gallery": ("cycle", "Portraits", ["previous", "combined"], ["Full", "Joint"]),
    "combined": ("stackpair", "Combined", ["exact", "joint"], ["Control", "Combined"]),
    "review": (
        "finalpair",
        "Motion",
        ["checkpoint", "balance"],
        ["Original", "Calibrated"],
    ),
    "calls": ("callpair", "Calls", ["grid512", "grid640"], ["512", "640"]),
    "speech": ("voicepair", "Speech", ["hold0", "hold4"], ["Standard", "Selective"]),
    "detail": ("detailpair", "Detail", ["up512", "native640"], ["512", "640"]),
    "light": ("lightpair", "Lighting", ["cue", "balance"], ["Cue", "Anchored"]),
    "portrait": ("facepair", "Face", ["balance", "portrait"], ["Global", "Local"]),
    "field": (
        "lightmap",
        "Light map",
        ["balance", "subpixel"],
        ["Channels", "Light map"],
    ),
    "tracked": ("trackpair", "Tracking", ["balance", "tracked"], ["Global", "Tracked"]),
    "color": ("castpair", "Color", ["balance", "cast5"], ["Base", "Guard"]),
    "ten": ("steadypair", "10 min", ["balance", "joint"], ["Channels", "Combined"]),
    "display": ("panelpair", "Upscaling", ["cubic5", "tempo5"], ["Cubic", "Temporal"]),
}


def speech_curves(folder, methods, segment):
    """Tick-aligned lip opening as percent of mouth width, plus its reference."""
    from phase2.analyze import rows

    name = segment["name"]
    scored = rows(folder.parent / "voicehold-sc", "metrics.jsonl", "clips")
    pair = {r["method"]: r for r in scored if f"{r['key']}-{r['shift']}" == name}
    n = segment["ticks"]
    if set(pair) != set(methods) or any(
        row["offset"] != segment["offset"]
        or row["pause"] != segment["pause"]
        or len(row["gaps"]) != n
        or row["reference"] != pair[methods[0]]["reference"]
        for row in pair.values()
    ):
        raise ValueError("Speech curves no longer match the movie")
    record = pair[methods[0]]
    raw = record["reference"]
    origin = media_clock.origin(record["key"])
    signals = [pair[method]["gaps"] for method in methods] + [
        ([None] * origin + raw)[:n]
    ]
    if len(signals[-1]) != n:
        raise ValueError("Short reference")
    return [
        [None if v is None else round(v * 100, 3) for v in signal] for signal in signals
    ]


PORTRAITS = {
    "call07": "Brick room",
    "call02": "Studio desk",
    "call08": "Home office",
    "call10": "Desk call",
    "call03": "Round glasses",
    "call04": "Thumbs up",
    "call06": "Fireworks",
    "call09": "Peace sign",
}


def gallery_data(root):
    """Pair within each grid. Never compare motion or pixels across grids."""
    from .preview import compare_cycle

    signature = None
    clips = []
    for width, job in ((512, "cycle"), (640, "cyclewide")):
        folder = root / job
        plan = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        done = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        calls = done["calls"]
        compare_cycle(calls, plan["order"])
        ticks = plan["ticks"]
        pts = [i for i in range(ticks) if (89 + i) % 25 != 24]
        match = [plan[k] for k in ("waveform", "samples", "ticks", "seed", "lead")]
        if (
            not done["checkpoint_exact"]
            or not done["state_equal"]
            or set(plan["order"]) != set(PORTRAITS)
            or done["displayed"] != len(pts)
            or (plan["width"], plan["height"]) != (width, width * 3 // 4)
            or ticks < 64
            or ticks > 448
            or ticks % 32
            or (signature is not None and match != signature)
        ):
            raise ValueError("Unmatched private WAV renders")
        signature = match
        for item in calls[:-1]:
            name = item["portrait"]
            curves = [item[k]["steps"] for k in ("before", "after")]
            if not (folder / (name + ".mp4")).is_file():
                raise FileNotFoundError(name)
            for curve in curves:
                if (
                    len(curve) != ticks
                    or curve[0] is not None
                    or not all(0 <= v <= 255 for v in curve[1:])
                ):
                    raise ValueError("Missing brightness measurements")
            clips.append(
                {
                    "id": name,
                    "shift": width,
                    "src": f"../{job}/{name}",
                    "points": pts,
                    "joins": list(range(32, ticks, 32)),
                    "short": ["Full", "Joint"],
                    "curves": curves,
                }
            )
    return clips


def gallery(root):
    return json.dumps(gallery_data(root), allow_nan=False, separators=(",", ":"))


def data_for(folder, section):
    if section == "gallery":
        return gallery(folder.parent)
    from phase2.analyze import rows

    timed = section in {"color", "ten"}
    local = section in {"portrait", "tracked", "field"}
    lighting = section == "light" or local
    _, _, methods, short = STUDIES[section]
    data = rows(folder, "segments.jsonl", "pairs")
    clips = []
    for r in data:
        name = r["name"]
        pattern = (
            r"light-(call07|call02|call08|call10)"
            if lighting
            else r"case-1-(call07|call02)-(0|8|16|24)"
        )
        if local:
            pattern = r"light-(call07|call02|call08|call10|call03|call04|call06|call09)"
        if section == "calls":
            pattern = r"call-(answer|math|search)"
        if section == "speech":
            pattern = r"case-1-(call07|call02)-(2|11|18|27)"
        if section == "color":
            pattern = r"color-(call02)-(0|108|174|234)"
        if section == "ten":
            pattern = r"ten-(call02|call07)-(" + "|".join(map(str, CLIPS)) + ")"
        match = re.fullmatch(pattern, name)
        if not match or r["methods"] != methods or r["stress"] != (section == "ten"):
            raise ValueError("Unexpected comparison or order")
        if not all((folder / (name + suffix)).is_file() for suffix in (".mp4", ".jpg")):
            raise FileNotFoundError(name)
        ticks = int(r["ticks"])
        if timed and (r["offset"] != 32 * int(match.group(2)) or ticks != 192):
            raise ValueError("Changed color sample")
        lines = r["change"]
        pts = [i for i in range(ticks) if (89 + r["offset"] + i) % 25 != 24]
        joins = [i for i in range(3, ticks - 9) if (r["offset"] + i) % 32 == 0]
        if section == "calls":
            pts = [i for i in range(ticks) if i % 25 != 24]
            start, end = r["marks"]
            if start != 107 or not (start < end < ticks and r["offset"] == 0):
                raise ValueError("Invalid response clock")
            joins = [start, end]
        if lighting:
            joins = [256, 384] if local else [384, 576]
            if (
                r["pause"] != [t / 25 for t in joins]
                or ticks != 2 * joins[1]
                or r["offset"]
            ):
                raise ValueError("Altered silent interval")
            from .voice_clock import pause

            joins = list(pause(ticks // 32))
        if (
            len(pts) != r["frames"]
            or not joins
            or len(lines) != 2
            or any(len(v) != ticks - (0 if lighting or timed else 1) for v in lines)
        ):
            raise ValueError("Incomplete frame measurements")
        curves = lines if lighting or timed else [[0, *line] for line in lines]
        if section == "speech":
            joins = [round(25 * t) for t in r["pause"]]
            if len(joins) != 2 or not 0 < joins[0] < joins[1] < ticks:
                raise ValueError("Unexpected pause markers")
            curves = speech_curves(folder, methods, r)
        clips.append(
            {
                "id": match.group(1),
                "shift": 0 if lighting or section == "calls" else int(match.group(2)),
                "src": "../" + folder.name + "/" + name,
                "points": pts,
                "joins": joins,
                "short": short,
                "curves": curves,
            }
        )
    expected = (
        3
        if section == "calls"
        else 2 * len(CLIPS)
        if section == "ten"
        else 4
        if section in {"light", "color"}
        else 8
    )
    if (
        len({(r["id"], r["shift"]) for r in clips}) != expected
        or len(clips) != expected
    ):
        raise ValueError("Missing pair")
    return json.dumps(clips, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )


def presentation(html, section):
    if section == "calls":
        html = (
            html.replace("Motion at the join", "From listening to speech")
            .replace("Original checkpoint", "512 × 384, enlarged")
            .replace("Five-tick correction", "640 × 480, native")
            .replace("Next join", "Next event")
            .replace(
                "Change in brightness between adjacent raw frames for both versions",
                "Mean pixel change between frames of the decoded replays",
            )
        )
        html = re.sub(
            r'<select id="face".*?</select>\s*<select id="phase".*?</select>',
            """<select id="face" aria-label="Reply"><option value="answer">Sunset</option>
            <option value="math">Arithmetic</option><option value="search">Search</option></select>
            <select id="phase" hidden aria-label="Timing"><option value="0">Phase 16</option></select>""",
            html,
            flags=re.DOTALL,
        )
        return re.sub(
            r'<p id="description">.*?</p>\s*<p id="description2">.*?</p>',
            """<p id="description">The two marks show when the question ends and the reply becomes audible.
            Only the avatar audio is included. Use “Next event” twice to jump to the first sound.</p>
            <p id="description2">Both sides use the same audio and timing. The larger grid also changes
            the motion. Across 24 matched replays the first sound landed together in 23.
            One other search replay took 0.64 s longer at 640. The curves show frame change,
            measured at a common size before the side-by-side encode.</p>""",
            html,
            flags=re.DOTALL,
        )
    if section == "speech":
        html = (
            html.replace("Motion at the join", "When speech resumes")
            .replace("Original checkpoint", "Standard timing")
            .replace("Five-tick correction", "Selective timing")
            .replace("Frame change", "Mouth opening (%)")
            .replace(
                "Change in brightness between adjacent raw frames for both versions",
                "Lip opening on standard, selective and reference frames",
            )
            .replace("Next join", "Next cue")
        )
        html = re.sub(
            r'(<select id="phase".*?>).*?</select>',
            lambda m: (
                m.group(1)
                + "".join(
                    f'<option value="{v}">Offset {v * 40} ms</option>'
                    for v in (2, 11, 18, 27)
                )
                + "</select>"
            ),
            html,
            flags=re.DOTALL,
        )
        html = re.sub(
            r'<p id="description">.*?</p>',
            """<p id="description">Watch the lips as the speaker pauses and starts again.
            The dashed lines mark the pause in the same audio on both sides.
            The pale green curve shows the mouth opening in the source recording.
            The two other curves follow the portraits, in percent of mouth width.</p>""",
            html,
            flags=re.DOTALL,
        )
        return re.sub(
            r'<p id="description2">.*?</p>',
            """<p id="description2">The right side changes which sounds the model attends to
            during quiet intervals just before speech. No audio moves. These four offsets
            reuse one recording. A smile may also register as an open mouth.</p>""",
            html,
            flags=re.DOTALL,
        )
    if section == "ten":
        html = (
            html.replace("Motion at the join", "Ten minutes on one clock")
            .replace("Original checkpoint", "Channel correction")
            .replace("Five-tick correction", "With light and color maps")
            .replace("Frame change", "Luma drift")
            .replace(
                "Change in brightness between adjacent raw frames for both versions",
                "Absolute change in full-frame luma from warm-up",
            )
        )
        options = []
        for block in CLIPS:
            minute, sec = divmod(int(block * 32 / 25), 60)
            label = " · Pause" if block in {89, 222, 384} else ""
            selected = " selected" if block == CLIPS[-1] else ""
            options.append(
                f'<option value="{block}"{selected}>{minute}:{sec:02d}{label}</option>'
            )
        html = re.sub(
            r'<select id="phase".*?</select>',
            '<select id="phase" aria-label="Time in replay">'
            + "".join(options)
            + "</select>",
            html,
            flags=re.DOTALL,
        )
        return re.sub(
            r'<p id="description">.*?</p>\s*<p id="description2">.*?</p>',
            """<p id="description">Look for changes in skin tone, shading and the wall.
      Both sides use the same motion and speech. The right also adjusts local light
      and color using the last warm-up frame.</p>
    <p id="description2">Each excerpt lasts 7.68 seconds. This stress test mixes four
      repeated recordings with early stops and long pauses. The lines show brightness
      drift over the whole picture before compression. Movement can change it too.</p>""",
            html,
            flags=re.DOTALL,
        )
    if section == "color":
        html = (
            html.replace("Motion at the join", "Color over five minutes")
            .replace("Original checkpoint", "Brightness only")
            .replace("Five-tick correction", "Brightness + color guard")
            .replace("Frame change", "Color drift")
            .replace(
                "Change in brightness between adjacent raw frames for both versions",
                "Facial chroma difference from the initial frame",
            )
            .replace('<select id="face"', '<select hidden id="face"')
            .replace('<option value="call07">Brick room</option>', "")
        )
        html = re.sub(
            r'<select id="phase".*?</select>',
            """<select id="phase" aria-label="Time in call">
          <option value="0">0:00 · Start</option>
          <option value="108">2:18 · Silent pause</option>
          <option value="174">3:43 · Speech</option>
          <option value="234" selected>4:59 · End</option>
        </select>""",
            html,
            flags=re.DOTALL,
        )
        return re.sub(
            r'<p id="description">.*?</p>\s*<p id="description2">.*?</p>',
            """<p id="description">Compare the cheek next to the bright monitor and the hairline.
      Both sides use the same denoised motion. Only the right applies a color correction when
      a broad tint develops.</p>
    <p id="description2">Choose a point in the five-minute stress test. Each sample lasts
      7.68 seconds. The lines show facial color difference from warm-up before compression.
      Pose and expression can change this score too.</p>""",
            html,
            flags=re.DOTALL,
        )
    if section == "combined":
        return (
            html.replace("Motion at the join", "Lighting and movement")
            .replace("Original checkpoint", "Full decoder")
            .replace("Five-tick correction", "Combined correction")
            .replace(
                "This replay\n      shows visual changes only.",
                "The control matched the previous checkpoint pixel for pixel. "
                "The right side uses the same motion latents with a shorter decode, "
                "a correction at each join and a local color adjustment. "
                "Compare the mouth, hair and wall as the lighting changes.",
            )
        )
    if section == "review":
        return html.replace("Five-tick correction", "Join + lighting").replace(
            "This replay\n      shows visual changes only.",
            "The right side corrects the feature mismatch at each join and steadies brightness using the warm-up frames.",
        )
    if section == "display":
        html = (
            html.replace("Motion at the join", "Output at 640 × 480")
            .replace("Original checkpoint", "Bicubic")
            .replace("Five-tick correction", "Temporal output layer")
            .replace("min(1024px, 94vw)", "min(1280px, 94vw)")
        )
        return re.sub(
            r'<p id="description">.*?</p>\s*<p id="description2">.*?</p>',
            """<p id="description">
      Both sides render the same motion at 512 × 384 and enlarge the result before
      rounding to 8-bit RGB. Pause on the hair, eyes or wall. Use the frame buttons to
      look for moving edges or extra shimmer.</p>
    <p id="description2">
      The right side uses a filter fitted to the portrait. It checks the previous
      frame to reduce shimmer in added detail. The chart uses uncompressed frames.</p>""",
            html,
            flags=re.DOTALL,
        )
    if section == "detail":
        return (
            html.replace("Motion at the join", "Native detail")
            .replace("Original checkpoint", "512 × 384 enlarged")
            .replace("Five-tick correction", "640 × 480 native")
            .replace(
                "This replay\n      shows visual changes only.",
                "The larger grid changes the noise samples, so pose and expression can also differ.",
            )
            .replace("min(1024px, 94vw)", "min(1280px, 94vw)")
        )
    if section in {"portrait", "field", "tracked", "light", "gallery"}:
        options = list(PORTRAITS.items())[: 4 if section == "light" else 8]
        html = re.sub(
            r'<select id="face".*?</select>',
            '<select id="face" aria-label="Portrait">'
            + "".join(f'<option value="{k}">{v}</option>' for k, v in options)
            + "</select>",
            html,
            flags=re.DOTALL,
        )
    if section == "gallery":
        html = re.sub(
            r'<select id="phase".*?</select>',
            """<select id="phase" aria-label="Render size">
            <option value="512">512 × 384</option>
            <option value="640">640 × 480</option></select>""",
            html,
            flags=re.DOTALL,
        )
        html = (
            html.replace("Motion at the join", "One voice, eight portraits")
            .replace("Original checkpoint", "Full decoder")
            .replace("Five-tick correction", "Joint correction")
            .replace("Frame change", "Brightness step")
            .replace('player.poster = clip.src + ".jpg";', "")
            .replace('preload="metadata"', 'preload="auto"')
            .replace("min(1024px, 94vw)", "min(1280px, 94vw)")
            .replace(
                "Math.max(...clip.curves.flat(), 4)",
                "Math.max(...clip.curves.flat(), 0.5)",
            )
        )
        return re.sub(
            r'<p id="description">.*?</p>\s*<p id="description2">.*?</p>',
            """<p id="description">Watch the face and background as the speaker pauses.
            Both sides use the same speech and motion. The right side uses a shorter decoder
            with a correction at each join and a lighting estimate from the opening frames.</p>
            <p id="description2">The lines show the change in average brightness from one raw frame to the next,
            out of 255. Movement can also change this number. Switching resolution changes
            the noise and can change the pose.</p>""",
            html,
            flags=re.DOTALL,
        )
    html = (
        html.replace("Motion at the join", "Lighting through a pause")
        .replace("Original checkpoint", "Listening cues")
        .replace("Five-tick correction", "Cues + light anchor")
        .replace("Next join", "Next cue")
        .replace("Frame change", "Light drift")
        .replace(
            "Change in brightness between adjacent raw frames for both versions",
            "Absolute change in average brightness from the last startup frame",
        )
        .replace('<select id="phase"', '<select hidden id="phase"')
        .replace('value="16" selected', 'value="16"')
    )
    if section in {"portrait", "tracked", "field"}:
        html = (
            html.replace("Lighting through a pause", "Light on the face")
            .replace("Listening cues", "Global light anchor")
            .replace("Cues + light anchor", "Global + local light")
            .replace("Light drift", "Face drift")
            .replace("average brightness from", "average face brightness from")
        )
        if section == "field":
            html = (
                html.replace("Light on the face", "Lighting across the frame")
                .replace("Global light anchor", "Decoder channels")
                .replace("Global + local light", "Light before rounding")
            )
        if section == "tracked":
            html = html.replace("Light on the face", "Following head motion").replace(
                "Global + local light", "Motion-adjusted light"
            )
        return re.sub(
            r'<p id="description">.*?</p>\s*<p id="description2">.*?</p>',
            """<p id="description">
      Both sides use the same movement. On the right, a small patch from the last
      warm-up frame guides the brightness around the face. Watch the skin near the
      eyes, the edges of the hair and the wall behind the head.</p>
    <p id="description2">
      The lines show how far average face brightness moved from the initial frame,
      out of 255. Pose and expression can also change this measure. Gaps mark missed
      detections. The longest digital silence runs from 7.32 s to 16.68 s, including the source pause.</p>""",
            html,
            flags=re.DOTALL,
        )
    html = re.sub(
        r'<p id="description">.*?</p>',
        """<p id="description">
      The longest digital silence runs from 13.72 s to 23.08 s, including the source pause.
      Check the background and skin tone through the pause. The lines show how far
      average brightness moves from the last warm-up frame, in units out of 255.
      Movement can change that number too.</p>""",
        html,
        flags=re.DOTALL,
    )
    return re.sub(
        r'<p id="description2">.*?</p>',
        """<p id="description2">
      Both sides share the same speech, motion history and 24 FPS playback limit.
      The test repeats a short recording. The right side adjusts decoder features
      using the last eight frames of the first warm-up block.</p>""",
        html,
        flags=re.DOTALL,
    )


def build(root, media="finalpair", *, section="review", include=None):
    if not re.fullmatch("[a-zA-Z0-9_-]+", media) or section not in STUDIES:
        raise ValueError("Expected one private study")
    payload = data_for(root / media, section)
    html = presentation(
        Path(__file__).with_suffix(".html").read_text(encoding="utf-8"), section
    )
    dest = root / section / "index.html"
    links = []
    for name, (_, label, _, _) in STUDIES.items():
        if name == section:
            links.append(f'<span aria-current="page">{label}</span>')
        elif (include and name in include) or (root / name / "index.html").is_file():
            links.append(f'<a href="../{name}/index.html">{label}</a>')
    if len(links) > 1:
        html = html.replace("Private replay", "".join(links))
    dest.parent.mkdir(exist_ok=True)
    html, n = re.subn(r"/\*PAIRS\*/\s*\[\]", lambda _: payload, html)
    if n != 1:
        raise RuntimeError("Missing data placeholder")
    dest.write_text(html, encoding="utf-8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private", type=Path)
    parser.add_argument("--media")
    choose = parser.add_mutually_exclusive_group()
    for mode in (
        "scale",
        "gallery",
        "calls",
        "combined",
        "speech",
        "light",
        "portrait",
        "tracked",
        "field",
        "color",
        "ten",
        "display",
        "all",
    ):
        choose.add_argument(
            "--" + mode,
            dest="section",
            action="store_const",
            const="detail" if mode == "scale" else mode,
        )
    args = parser.parse_args()
    root = args.private
    keys = list(STUDIES) if args.section == "all" else [args.section or "review"]
    if args.section == "all" and not all(
        (root / folder / "complete.json").is_file() for folder in ("cycle", "cyclewide")
    ):
        keys.remove("gallery")
    if args.section in ("all", "gallery") and args.media:
        parser.error("Choose a study to override its job")
    for k in keys:
        print(
            build(
                root,
                args.media or STUDIES[k][0],
                section=k,
                include=keys,
            )
        )
