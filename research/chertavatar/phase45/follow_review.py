"""Build and read private, balanced ratings. Keep the answer key outside the review."""

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

from .design import TRANSFER

PANELS = ("whole4", "split4", "split2")
TAGS = ("eyes", "mouth", "motion", "color")
N = 5


def schedule(seed):
    rng = random.Random(seed)
    keys = [(p[4:], t, i) for p in TRANSFER for t in range(2) for i in range(2)]
    # Alternate 2:3 and 3:2 across scenes, exactly 16 left and 16 right per viewer.
    viewers = {str(k): [] for k in range(1, N + 1)}
    for group in range(0, len(keys), 2):
        left = set(rng.sample(list(viewers), 2))
        for i in (0, 1):
            for name, items in viewers.items():
                items.append((*keys[group + i], int((name in left) ^ bool(i))))
    for rows in viewers.values():
        for _ in range(10000):
            rng.shuffle(rows)
            if all(a[0] != b[0] for a, b in pairwise(rows)):
                break
        else:
            raise RuntimeError("Cannot separate adjacent portraits")
    return viewers


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def audio_hash(path):
    return hashlib.sha256(
        subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-",
            ]
        )
    ).hexdigest()


def encode(src, dst, spec, sound):
    p, row, arm, rev = spec
    path = src / (p + ".mp4")
    a, b = arm + rev, arm + 1 - rev
    code = hashlib.sha256((digest(path) + str(spec)).encode()).hexdigest()[:18] + ".mp4"
    out = dst / code
    filt = (
        f"[0:v]split=2[x][y];[x]crop=512:384:{512 * a}:{384 * row}[a];"
        f"[y]crop=512:384:{512 * b}:{384 * row}[b];[a][b]hstack=inputs=2[v]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-filter_complex_threads",
            "1",
            "-i",
            str(path),
            "-filter_complex",
            filt,
            "-map",
            "[v]",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "fast",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    v, audio = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)]
        )
    )["streams"]
    if (v["width"], v["height"], v["nb_frames"], v["avg_frame_rate"]) != (
        1024,
        384,
        "64",
        "25/1",
    ):
        raise ValueError("Incorrect visual clock")
    if any(
        float(z["start_time"]) != 0 or float(z["duration"]) != 2.56 for z in (v, audio)
    ):
        raise ValueError("Changed audio/video boundary")
    if audio_hash(out) != sound:
        raise ValueError("Altered sound")
    return {
        "file": code,
        "sha256": digest(out),
        "portrait": p,
        "window": ["early", "late"][row],
        "pair": arm,
        "A": PANELS[a],
        "B": PANELS[b],
    }


def build(src, root, seed):
    manifest = json.loads((src / "complete.json").read_text())
    order = schedule(seed)
    dest = root / "review"
    clips = dest / "clips"
    clips.mkdir(parents=True, exist_ok=False)
    specs = sorted({r for scenes in order.values() for r in scenes})
    for p in TRANSFER:
        if digest(src / (p[4:] + ".mp4")) != manifest[p[4:]]["media"]:
            raise ValueError("Unverified source")
    sounds = {k: audio_hash(src / (k + ".mp4")) for k in manifest}
    if len(set(sounds.values())) != 1:
        raise ValueError("Expected the same matched recordings")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = pool.map(lambda s: encode(src, clips, s, sounds[s[0]]), specs)
        files = dict(zip(specs, results, strict=True))
    if len(files) != 64 or len({f["file"] for f in files.values()}) != 64:
        raise ValueError("Incorrect number of comparisons")
    template = Path(__file__).with_name("follow_review.html").read_text(encoding="utf8")
    key = {}
    for name, rows in order.items():
        key[name] = [files[r] for r in rows]
        public = [{k: files[r][k] for k in ("file", "sha256")} for r in rows]
        content = json.dumps({"panel": name, "scenes": public}, separators=(",", ":"))
        (dest / f"panel-{name}.html").write_text(
            template.replace("/*STUDY*/", content), encoding="utf8"
        )
    (root / "private-key.json").write_text(json.dumps(key, indent=2))
    print("Verified", len(files), "presentation orders with matched audio and clocks")


def consensus(votes):
    """Only pool complete panels. Flag individual methods and named defects."""
    for portrait, window, pair in sorted(
        {(v["portrait"], v["window"], v["pair"]) for v in votes}
    ):
        scenes = [
            v
            for v in votes
            if (v["portrait"], v["window"], v["pair"]) == (portrait, window, pair)
        ]
        if len(scenes) != N or len({v["panel"] for v in scenes}) != N:
            raise ValueError("Missing or duplicate judgments")
        methods = PANELS[pair : pair + 2]
        counts = Counter(q["preferred"] for q in scenes)
        row = {"portrait": portrait, "window": window, "pair": pair}
        for k in (*PANELS, "Tie", "Neither"):
            row["prefer_" + k] = (
                counts[k] if k in (*methods, "Tie", "Neither") else None
            )
        for key in PANELS:
            for tag in TAGS:
                col = key + "_" + tag
                row[col] = sum(v[col] for v in scenes) if key in methods else None
        row["inspect"] = " | ".join(
            k
            for k, count in row.items()
            if k not in {"portrait", "window", "pair"}
            and count is not None
            and count >= 4
        )
        yield row


def package(root, number, dest):
    """Export a single reviewer panel without the assignment key or alternate cuts."""
    key = json.loads((root / "private-key.json").read_text())
    items = key[str(number)]
    if len(items) != 32 or len({q["file"] for q in items}) != 32:
        raise ValueError("Incomplete or duplicate clips")
    scenes = [{k: r[k] for k in ("file", "sha256")} for r in items]
    content = json.dumps(
        {"panel": str(number), "scenes": scenes}, separators=(",", ":")
    )
    html = (
        Path(__file__)
        .with_name("follow_review.html")
        .read_text(encoding="utf8")
        .replace("/*STUDY*/", content)
    )
    if html != (root / "review" / f"panel-{number}.html").read_text(encoding="utf8"):
        raise ValueError("Review page differs from answer key")
    files = {}
    for r in scenes:
        name = r["file"]
        if not re.fullmatch("[a-f0-9]{18}[.]mp4", name):
            raise ValueError("Unexpected clip name")
        data = (root / "review" / "clips" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Review clip changed")
        files["clips/" + name] = data
    with zipfile.ZipFile(dest, "x") as z:
        z.writestr("index.html", html)
        for name, data in files.items():
            z.writestr(name, data)


def summarize(root, responses):
    key = json.loads((root / "private-key.json").read_text())
    panels = set()
    votes = []
    for path in responses:
        data = json.loads(path.read_text(encoding="utf8"))
        name = data["panel"]
        if name in panels or name not in key or len(data["votes"]) != 32:
            raise ValueError("Duplicate, unknown or incomplete panel")
        panels.add(name)
        for i, (record, answer) in enumerate(
            zip(key[name], data["votes"], strict=True)
        ):
            choice = answer["choice"]
            if answer["sha256"] != record["sha256"] or choice not in (
                "A",
                "B",
                "Tie",
                "Neither",
            ):
                raise ValueError("Invalid rating")
            vote = {
                "panel": name,
                "scene": i + 1,
                "portrait": record["portrait"],
                "window": record["window"],
                "pair": record["pair"],
                "preferred": record.get(choice, choice),
            }
            for side in ("A", "B"):
                tags = answer[side]
                if not isinstance(tags, list) or not set(tags) <= set(TAGS):
                    raise ValueError("Invalid observation")
                for tag in TAGS:
                    vote[record[side] + "_" + tag] = int(tag in tags)
            votes.append(vote)
    if votes:
        summary = list(consensus(votes)) if len(panels) == N else []
        if summary and len(summary) != 32:
            raise ValueError("Wrong comparison count")
        # A partial export cannot block later import of the full panel.
        filename = (
            "responses.csv" if summary else f"partial-{'-'.join(sorted(panels))}.csv"
        )
        with (root / filename).open("x", newline="") as fp:
            w = csv.DictWriter(
                fp, fieldnames=sorted(set().union(*(x.keys() for x in votes)))
            )
            w.writeheader()
            w.writerows(votes)
        if summary:
            with (root / "consensus.csv").open("x", newline="") as fp:
                w = csv.DictWriter(fp, fieldnames=list(summary[0]))
                w.writeheader()
                w.writerows(summary)
    print(
        len(panels), "of", N, "panels complete", Counter(v["preferred"] for v in votes)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--responses", type=Path, nargs="*", default=[])
    p.add_argument(
        "--package",
        type=int,
        choices=range(1, N + 1),
        help="Create one private ZIP inside root",
    )
    args = p.parse_args()
    if args.source:
        build(args.source, args.root, args.seed)
    if args.package:
        package(args.root, args.package, args.root / f"panel-{args.package}.zip")
    summarize(args.root, args.responses)
