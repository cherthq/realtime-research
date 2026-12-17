"""Create private, time-checked two-up video. Only selected portraits leave the host."""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .landmarks import OLD
from .sequence import FS, signal


def visible(n, start=0):
    ticks = np.arange(n)
    return ticks[(89 + ticks + start) % 25 != 24]


class Movie:
    def __init__(self, root, key, ident):
        self.start = 0
        self.fork = False
        if ident.count(":") == 2:
            self.replay(root, key, ident)
            return
        if ident in OLD:
            job, method = OLD[ident]
            self.src = Path(os.environ["CHERT_PREV"]) / job
        else:
            job, method = ident.split(":")
            self.src = root.parent / job
        self.name = ident
        self.key, self.method = key, method
        info = json.loads((self.src / "protocol.json").read_text())
        self.mixed = info.get("mixed", False)
        self.blocks = info.get("blocks", 24)
        self.index = {}
        if not (self.src / "complete.json").is_file():
            raise ValueError("Incomplete source")
        for raw in (self.src / "blocks.jsonl").read_text().splitlines():
            r = json.loads(raw)
            if r["portrait"] == key and r["method"] == method:
                if r["i"] in self.index:
                    raise ValueError("Duplicate source")
                self.index[r["i"]] = r
        if set(self.index) != set(range(self.blocks)):
            raise ValueError("Incomplete source or unknown arm")
        self.pcm = signal(self.blocks, self.mixed)
        if info.get("pcm") != hashlib.sha256(self.pcm.tobytes()).hexdigest():
            raise ValueError("Wrong audio source")

    def replay(self, root, key, ident):
        from .horizon import audio
        from .rescue import read

        job, self.method, block = ident.split(":")
        self.name, self.key = ident, key
        self.src = root.parent / job
        protocol, rows = read(self.src)
        at = int(block)
        if protocol["portrait"] != key or not protocol["save"]:
            raise ValueError("Wrong replay or unsaved frames")
        source = root.parent / protocol["source"]
        n = json.loads((source / "protocol.json").read_text())["blocks"]
        full = audio(n)
        if hashlib.sha256(full.tobytes()).hexdigest() != protocol["pcm"]:
            raise ValueError("Replay audio mismatch")
        self.start = at * 32
        self.fork = True
        (self.blocks,) = [b - a for a, b in protocol["ranges"] if a == at]
        self.pcm = full[self.start * FS : (self.start + self.blocks * 32) * FS]
        self.index = {
            r["i"] - at: r for r in rows if r["arm"] == self.method and r["start"] == at
        }
        if set(self.index) != set(range(self.blocks)):
            raise ValueError("Missing replay frames")

    def load(self, i):
        name = (
            f"{self.method}-{self.start // 32 + i}.npy"
            if self.fork
            else f"{self.key}-{self.method}-{i}.npy"
        )
        y = np.load(self.src / name, allow_pickle=False)
        if (
            y.shape != (32, 384, 512, 3)
            or hashlib.sha256(y.tobytes()).hexdigest() != self.index[i]["sha"]
        ):
            raise ValueError("Changed source")
        return y


def encode(left, right, path):
    if (
        left.start != right.start
        or left.key != right.key
        or not np.array_equal(left.pcm, right.pcm)
    ):
        raise ValueError("Different identity or utterances")
    n = left.blocks * 32
    if visible(n, left.start)[0] != 0 or visible(n, left.start)[-1] != n - 1:
        raise ValueError("Select a cut with complete first and final display ticks")
    sound = path.with_suffix(".pcm")
    sound.write_bytes(left.pcm[: n * FS].tobytes())
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1024x384",
        "-framerate",
        "25",
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-ar",
        "48000",
        "-ac",
        "1",
        "-i",
        str(sound),
        "-map_metadata",
        "-1",
        "-vf",
        f"select=not(eq(mod(n+{89 + left.start}\\,25)\\,24))",
        "-fps_mode",
        "vfr",
        "-threads",
        "5",
        "-c:v",
        "libx264",
        # Keep decode order equal to presentation order. A skipped tick
        # before the last picture can otherwise shorten MP4 stream.duration
        # by 40 ms even when the final timestamps are correct.
        "-bf",
        "0",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(path),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as job:
            for i in range(left.blocks):
                xy = np.concatenate([left.load(i), right.load(i)], axis=2)
                job.stdin.write(xy.tobytes())
            job.stdin.close()
            if job.wait():
                raise RuntimeError("Could not encode panel")
    finally:
        sound.unlink(missing_ok=True)
    return verify(path, n, left.start)


def verify(path, n, start=0):
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_frames",
                "-show_streams",
                "-show_entries",
                "frame=media_type,best_effort_timestamp_time:stream=codec_type,start_time,duration,width,height,sample_rate",
                str(path),
            ]
        )
    )
    pts = [
        float(x["best_effort_timestamp_time"])
        for x in data["frames"]
        if x["media_type"] == "video"
    ]
    expected = visible(n, start) / 25
    if len(pts) != len(expected) or np.max(np.abs(pts - expected)) > 0.0001:
        raise ValueError("The output changed the publication cadence")
    vid, aud = data["streams"]
    if (vid["width"], vid["height"], int(aud["sample_rate"])) != (1024, 384, 48000):
        raise ValueError("Wrong publication geometry or audio rate")
    for stream in (vid, aud):
        if (
            abs(float(stream["start_time"])) > 0.001
            or abs(float(stream["duration"]) - n / 25) > 0.002
        ):
            raise ValueError("Endpoint drift")
    return {
        "samples": n * FS,
        "frames": len(pts),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+", help="portrait/nameA/nameB")
    p.add_argument("--seed", default=472991, type=int)
    a = p.parse_args()
    order = random.Random(a.seed)
    seen = set()
    records = []
    for j, v in enumerate(a.pairs):
        key, *items = v.split("/")
        if len(items) != 2 or items[0] == items[1] or (key, frozenset(items)) in seen:
            raise ValueError("Invalid pair")
        seen.add((key, frozenset(items)))
        order.shuffle(items)
        left, right = [Movie(ROOT, key, s) for s in items]
        file = f"scene-{j + 1}.mp4"
        stats = encode(left, right, ROOT / file)
        r = dict(
            file=file,
            key=key,
            a=left.name,
            b=right.name,
            start=left.start / 25,
            **stats,
        )
        records.append(r)
        print(file, stats["frames"], stats["samples"])
    with (ROOT / "pairs.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (ROOT / "review.js").write_text("window.scenes=" + json.dumps(records) + ";\n")
    shutil.copyfile(Path(__file__).with_name("review.html"), ROOT / "index.html")
    (ROOT / "complete.json").write_text(
        json.dumps({"videos": len(records), "seed": a.seed})
    )


if __name__ == "__main__":
    main()
