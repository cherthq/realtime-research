"""Build a private side-by-side replay. Media stays under its original job path."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .analyze import check_design, content_window, rows

LABELS = {
    "two": "Original · 32 frames",
    "temporary": "Split, published together",
    "queue7": "16 frames · keep queue",
    "stream7": "16 frames · replace idle",
    "paired7": "16 frames · paired H.264",
    "stream3": "16 frames · 120 ms lookahead",
    "stream0": "16 frames · no lookahead",
    "noabort7": "16 frames · finish old render",
    "inset7": "16 frames · flexible start",
    "cue7": "16 frames · listening cue",
    "standby7": "16 frames · prepare listening",
    "guarded7": "16 frames · timed delivery",
}
CASES = {
    "pulse": (
        "Test tone",
        "A generated waveform checks audio continuity and timing. This test has no caller or spoken words.",
    ),
    "math": (
        "Arithmetic",
        "The caller corrects a search request and asks what two plus three is. “Five” follows the start of the voice by roughly a third of a second.",
    ),
    "answer": (
        "Sunset",
        "The first words are “Sure, at sunset.” The word “sunlight” marks the start of the explanation. An earlier false start is excluded.",
    ),
    "search": (
        "Search",
        "The avatar acknowledges a search request. The recording ends before a factual answer.",
    ),
    "a": (
        "Request A",
        "Silent input marker for a request to speak. There is no spoken question.",
    ),
    "b": (
        "Request B",
        "Silent input marker for a request to speak. There is no spoken question.",
    ),
}


def item(root, job, key, protocol, entries):
    name, note = CASES[key]
    phase = protocol["phases"][0]
    cards = {}
    interruption = protocol["cut_ms"] is not None
    for method in protocol["methods"]:
        samples = sorted(
            [r for r in entries if r["name"] == key and r["mode"] == method],
            key=lambda r: r["phase"],
        )
        selected = next(r for r in samples if r["phase"] == phase)
        filename = f"{key}-{phase}-{method}.mp4"
        if not (root / job / filename).is_file():
            raise ValueError(f"Run {job} with --movie to use the review page")
        delays = [r["delay_ms"] for r in samples]
        idle = [r["idle_ms"] for r in samples if r.get("idle_ms") is not None]
        cards[method] = {
            "label": LABELS[method],
            "src": "../" + job + "/" + filename,
            "onset": selected["delay_ms"],
            "median": float(np.median(delays)),
            "p95": float(np.percentile(delays, 95)) if len(samples) >= 20 else None,
            "stages": selected["stages"],
            "samples": [
                [
                    v["phase"],
                    v["idle_ms"] if interruption else v["delay_ms"],
                    v["cut_ms"],
                ]
                for v in samples
            ],
            "gaps": sum(v["gaps_ms"] > 0.05 for v in samples),
            "gap": selected["gaps_ms"],
            "cut": selected["cut_ms"],
            "untilIdle": selected.get("idle_ms"),
            "medianIdle": float(np.median(idle)) if len(idle) == len(samples) else None,
            "maxGap": max(v["gaps_ms"] for v in samples),
            "answer": content_window(selected, protocol["traces"][key]),
        }
    if key == "math" and "temporary" in cards:
        name = "Joined halves"
        note = (
            "The earlier renderer waits for both halves before sending anything. "
            "Compare it with sending one half at a time while keeping the queue. "
            "These eight start positions repeat the arithmetic question."
        )
    if not interruption:
        for p in protocol["phases"]:
            pair = [r for r in entries if r["phase"] == p and r["name"] == key]
            if len({(r["marker_ms"], r["input_sha"]) for r in pair}) != 1:
                raise ValueError("Unmatched inputs")
    if interruption:
        name = "Standby" if "standby7" in cards else "Interruption"
        note = "A simulated cancellation cuts the reply. Video already sent to the player can continue after the audio stops. The time to the next listening packet includes any visible hold."
        off_target = sum(
            abs(r["cut_error_ms"]) > 20 for r in entries if r["name"] == key
        )
        if off_target:
            note += (
                f" In {off_target} of {len(cards) * len(protocol['phases'])} runs, "
                "the cut missed its target by more than 20 ms. "
                "Times below start at the actual cut."
            )
    if "paired7" in cards:
        name = "Codec · " + ("Cut" if interruption else name)
        note = (
            "Both versions send 16 frames at a time. Paired H.264 starts a new "
            "keyframe every 32 frames. Watch the background between packets. "
        ) + note
    return {
        "name": name,
        "note": note,
        "phase": phase,
        "n": len(protocol["phases"]),
        "marker": selected["marker_ms"],
        "clips": cards,
        "interruption": interruption,
        "word": "Sunlight" if key == "answer" else "Five",
    }


def build(root, jobs):
    data = []
    for job in jobs:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job):
            raise ValueError("Expected a job name")
        folder = root / job
        p = json.loads((folder / "protocol.json").read_text())
        records = rows(folder, "playback.jsonl", "turns")
        check_design(
            folder, records, {"traces": "name", "methods": "mode", "phases": "phase"}
        )
        for key in p["traces"]:
            if "standby7" in p["methods"] and p["cut_ms"] is None and key == "answer":
                # Same source as the longer main comparison. Its uncut standby
                # control is reported in the numeric evidence.
                continue
            data.append(item(root, job, key, p, records))
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    if all(
        (root / "restarts" / (name + ".mp4")).is_file()
        for name in ("restart", "lookahead")
    ):
        template = template.replace('id="restart" hidden', 'id="restart"')
    dest = root / "review" / "index.html"
    dest.parent.mkdir(exist_ok=True)
    values = json.dumps(data, allow_nan=False, ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    if template.count('"PHASE2_REPLAYS"') != 1:
        raise ValueError("Unexpected review template")
    dest.write_text(template.replace('"PHASE2_REPLAYS"', values), encoding="utf-8")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    print(build(args.root, args.jobs))
