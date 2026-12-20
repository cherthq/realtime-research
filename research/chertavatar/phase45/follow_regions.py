"""Compare fixed color probes at the same 25 Hz ticks, raw and H.264 decoded.

Names denote approximate patches in selected scenes. They are not semantic
segmentation. Check the private contact images before interpreting any alarm.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

# Boxes in 512 x 384 source pixels. Measure on a fixed 4 px grid.
BOXES = {
    "call04": {
        "cheek": (170, 110, 195, 140),
        "neck": (180, 230, 245, 256),
        "shirt": (125, 292, 236, 350),
        "wall": (322, 22, 506, 190),
        "chair": (320, 204, 410, 292),
        "edge": (421, 240, 510, 380),
    },
    "call09": {
        "cheek": (165, 110, 190, 138),
        "neck": (153, 216, 208, 262),
        "shirt": (62, 270, 122, 335),
        # Exploratory only. The first alarm on 09 appeared along this edge.
        "sleeve": (0, 236, 108, 372),
        "wall": (390, 25, 500, 170),
        "chair": (335, 195, 405, 247),
        "edge": (418, 244, 510, 332),
    },
    "call10": {
        "cheek": (230, 191, 267, 220),
        "neck": (290, 350, 320, 375),
        "shirt": (393, 324, 455, 370),
        "wall": (10, 64, 100, 196),
        "edge": (426, 28, 501, 90),
    },
}


def regions(who):
    return {"all": (0, 0, 512, 384), "center": (128, 96, 384, 288), **BOXES[who]}


def measures(y, who):
    if y.ndim != 4 or y.shape[1:] != (384, 512, 3) or y.dtype != np.uint8:
        raise ValueError("Invalid input video")
    grid = y[:, 2::4, 2::4].astype(np.float32)
    for area, (x1, y1, x2, y2) in regions(who).items():
        a, b, c, d = [(v + 1) // 4 for v in (x1, y1, x2, y2)]
        v = grid[:, b:d, a:c]
        r, g, blue = v.transpose(3, 0, 1, 2)
        luma = 0.299 * r + 0.587 * g + 0.114 * blue
        cb = (blue - luma) * 0.564
        cr = (r - luma) * 0.713
        green = (g >= 192) & (g - r >= 96)
        yield area, np.stack([f.mean((1, 2)) for f in (luma, cb, cr, green)], axis=-1)


def frames(path, span, arm, rows):
    clip = []
    for i in span:
        f = np.load(path / arm / f"{i}.npy", allow_pickle=False)
        if (
            f.shape != (32, 384, 512, 3)
            or hashlib.sha256(f.tobytes()).hexdigest() != rows[arm, i]["sha"]
        ):
            raise ValueError("Unverified frames")
        clip.append(f)
    return np.concatenate(clip)


def process(job):
    from inputs import ROOT

    folder, who, arm, span, logs = job
    label = f"{who}-{arm}-{span.start}"
    src = frames(folder, span, arm, logs)
    options = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2"]
    dst = ROOT / (label + ".mp4")
    if arm in ("plain", "trim", "whole-" + who):
        subprocess.run(
            [
                *options,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "512x384",
                "-r",
                "25",
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-crf",
                "22",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                "-movflags",
                "+faststart",
                str(dst),
            ],
            check=True,
            input=src.tobytes(),
        )
        result = subprocess.check_output(
            [
                *options,
                "-i",
                str(dst),
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )
        out = np.frombuffer(result, dtype=np.uint8).reshape(src.shape)
        pipeline = [("raw", src), ("h264", out)]
    else:
        pipeline = [("raw", src)]
    with (ROOT / (label + ".csv")).open("x", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["key", "arm", "clock", "area", "tick", "y", "cb", "cr", "green"])
        for stage, arr in pipeline:
            for area, track in measures(arr, who):
                w.writerows(
                    [
                        who,
                        arm,
                        stage,
                        area,
                        t + span.start * 32,
                        *[round(float(z), 8) for z in row],
                    ]
                    for t, row in enumerate(track)
                )
    # Keep a matched overview at four ticks per window, plus the two peak ticks.
    from PIL import Image, ImageDraw

    stats = dict(measures(src, who))
    peaks = [np.argmax(stats[a][:, 3]) for a in ["all", "center"]]
    positions = [0, len(src) // 4, len(src) // 2, len(src) - 1, *peaks]
    sheet = Image.new("RGB", (3 * 512, 2 * 404), (19, 24, 31))
    paint = ImageDraw.Draw(sheet)
    for idx, t in enumerate(positions):
        x, y = (idx % 3) * 512, (idx // 3) * 404
        paint.text(
            (x + 5, y + 1),
            f"{who}  {arm}  tick {t + span.start * 32}   {100 * stats['all'][t, 3]:.2f}%",
        )
        sheet.paste(Image.fromarray(src[t]), (x, y + 20))
    sheet.save(ROOT / (label + ".jpg"), quality=94)
    print(label, len(src), flush=True)
    return {
        "name": label,
        "frames": len(src),
        "peak": max(float(stats[k][:, 3].max()) for k in ["all", "center"]),
        "sha": hashlib.sha256(dst.read_bytes()).hexdigest() if dst.is_file() else None,
    }


def main():
    from multiprocessing import get_context

    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    runs = []
    for job in a.jobs:
        path = ROOT.parent / job
        protocol = json.loads((path / "protocol.json").read_text())
        complete = json.loads((path / "complete.json").read_text())
        logs = [
            json.loads(x) for x in (path / "decodes.jsonl").read_text().splitlines()
        ]
        by_id = {(r["arm"], r["i"]): r for r in logs}
        if len(by_id) != len(logs):
            raise ValueError("Duplicated frame")
        if "portrait" in protocol:
            who = protocol["portrait"]
            for name in ("plain", "trim"):
                for start, end in complete["windows"]:
                    runs.append((path, who, name, range(start, end), by_id))
            for name in complete["trials"]:
                idx = [i for n, i in by_id if n == name]
                if len(idx) != 12 or idx != list(range(idx[0], idx[0] + 12)):
                    raise ValueError("Incomplete branch")
                runs.append((path, who, name, range(idx[0], idx[0] + 12), by_id))
        else:
            for study in protocol["studies"]:
                src = ROOT.parent / study
                who = json.loads((src / "protocol.json").read_text())["portrait"]
                for start, end in json.loads((src / "complete.json").read_text())[
                    "windows"
                ]:
                    runs.append((path, who, "whole-" + who, range(start, end), by_id))
    with get_context("spawn").Pool(a.workers) as work:
        result = work.map(process, runs)
    (ROOT / "complete.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
