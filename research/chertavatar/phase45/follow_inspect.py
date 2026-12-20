"""Construct local contact sheets of the detector events. No ratings are inferred."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .face_report import spans
from .follow_tracks import PEOPLE, SEEDS, eyes, scales, starts
from .long_face import DENSE, TICK, measured


def font():
    for face in ["segoeui.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(face, 14)
        except OSError:
            continue
    return ImageFont.load_default()


def decode(path, digest, w, h, count, panels=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Invalid archive")
    opts = ["-vf", "crop=512:384:0:0"] if panels else []
    stream = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            *opts,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(stream, dtype=np.uint8).reshape(count, h, w, 3)


def append(sheet, info, frames, ts, view, name, first, last, left, right, edge):
    assigned = [int(left.sum()), int(right.sum())]
    record = {
        "name": name,
        "first": int(first),
        "last": int(last),
        "original": assigned[0],
        "mirror": assigned[1],
        "overlap": int((left & right).sum()),
        "edge": bool(edge),
    }
    info.append(record)
    a = Image.new("RGB", (924, 124), "#121819")
    d = ImageDraw.Draw(a)
    f = font()
    for r, text in enumerate(
        [
            name.replace("call", ""),
            f"t {first} to {last}" + (" *" if edge else ""),
            f"{assigned[0] * 40} / {assigned[1] * 40} ms",
        ]
    ):
        d.text((6, 26 + 23 * r), text, fill="white" if r == 0 else "#b4cad4", font=f)
    for j, i in enumerate(ts):
        im = Image.fromarray(frames[i]).crop(view)
        a.paste(im.resize((149, 120), Image.Resampling.LANCZOS), (166 + j * 151, 0))
    sheet.append(a)


def save(rows, info, out, name):
    pd.DataFrame(info).to_csv(out / (name + ".csv"), index=False)
    n = 9
    for start in range(0, len(rows), n):
        sub = rows[start : start + n]
        a = Image.new("RGB", (924, 124 * len(sub) + 34), "#121819")
        d = ImageDraw.Draw(a)
        d.text((6, 8), "Original / mirror", font=font(), fill="#a6e8df")
        for j, text in enumerate(["Before", "Start", "Middle", "Last", "After"]):
            d.text((170 + j * 151, 8), text, font=font(), fill="#a6e8df")
        for j, q in enumerate(sub):
            a.paste(q, (0, 34 + j * 124))
        a.save(out / f"{name}-{start // n + 1}.jpg", quality=94)


def previous(archive, out):
    root = archive / "light_gallery"
    meta = json.loads(
        (root / "data.js").read_text().strip().split("=", 1)[1].strip(";")
    )
    refs = scales(archive)
    rows, info = [], []
    for k in PEOPLE:
        name = "longc" + k[-2:]
        data = next(c for c in meta if c["names"][0] == name)
        coords = pd.read_csv(archive / ("drift" + name[4:]) / (name + ".csv"))
        marks = np.zeros((2, len(TICK)), bool)
        for flip in (0, 1):
            x = measured(archive, name, k, flip, "mirror10")
            lid = (x[:, :2] / refs[k, flip]).mean(axis=1)
            for a, b in eyes(np.where(DENSE, lid, np.nan)):
                marks[flip, a:b] = True
        for a, b in spans(marks.any(axis=0)):
            t, u = TICK[a], TICK[b - 1]
            src = next(w for w in data["clips"] if w["begin"] <= t and w["end"] > u)
            images = decode(
                root / src["file"],
                src["sha256"],
                512,
                384,
                src["end"] - src["begin"],
                True,
            )
            pos = (
                np.clip(
                    [t - 6, t, (t + u) // 2, u, u + 6], src["begin"], src["end"] - 1
                )
                - src["begin"]
            )
            x, y = [int(coords[c].iloc[a:b].median()) for c in ["cx", "cy"]]
            radius = 1.1 * coords["size"].iloc[a:b].median()
            view = (x - radius, y - radius, x + radius, y + 0.6 * radius)
            edge = t == src["begin"] or u + 1 == src["end"]
            append(rows, info, images, pos, view, name, t, u, *marks[:, a:b], edge)
    save(rows, info, out, "archived")


def silent_sheet(video, who, tracks, out):
    """Capture changes flagged by either orientation under all-silent input."""
    rows = []
    for line, seed in enumerate(SEEDS):
        stem = f"{who}-{seed}-0-0"
        g = tracks[tracks.name == stem].pivot(index="i", columns="flip", values="gape")
        moments = [list(starts(g[flip])) for flip in (0, 1)]
        times = []
        for t in sorted(set(moments[0] + moments[1])):
            if not times or t - times[-1] > 3:
                times.append(t)
        for t in times:
            sheet = Image.new("RGB", (960, 148), "#14213b")
            draw = ImageDraw.Draw(sheet)
            labels = ["+" if any(0 <= i - t <= 3 for i in m) else "–" for m in moments]
            for j, s in enumerate([str(seed), "Tick " + str(t), " / ".join(labels)]):
                draw.text((8, 32 + 22 * j), s, font=font(), fill="white")
            for j, index in enumerate(np.clip([t - 8, t - 3, t, t + 4, t + 8], 0, 95)):
                start = line * 256
                shot = video[index, start + 12 : start + 224, 256 + 8 : 512 - 8]
                sheet.paste(
                    Image.fromarray(shot).resize((168, 148), Image.Resampling.LANCZOS),
                    (100 + j * 172, 0),
                )
            rows.append(sheet)
    if rows:
        result = Image.new("RGB", (960, len(rows) * 150), "#14213b")
        for i, row in enumerate(rows):
            result.paste(row, (0, i * 150))
        result.save(out / (who + "-reopening.jpg"), quality=94)


def fresh(root, proof, out):
    folder = root / "eyereel"
    meta = json.loads((folder / "complete.json").read_text())
    spells = pd.read_csv(proof / "spells.csv")
    tracks = pd.read_csv(root / "faces01" / "tracks.csv")
    rows, info = [], []
    for k in PEOPLE:
        video = decode(folder / (k + ".mp4"), meta[k], 1280, 1024, 96)
        silent_sheet(video, k, tracks, out)
        for name, q in spells[spells.name.str.startswith(k + "-")].groupby("name"):
            _, seed, label = name.split("-", 2)
            r = SEEDS.index(int(seed))
            col = ["whole", "0-0", "1-0", "0-1", "1-1"].index(label)
            x = col * 256
            y = r * 256
            view = (x + 18, y, x + 238, y + 176)
            flags = np.zeros((2, 96), bool)
            for flip, a, b in q[["mirror", "start", "stop"]].itertuples(index=False):
                flags[flip, a:b] = True
            for a, b in spans(flags.any(axis=0)):
                pos = np.clip([a - 6, a, (a + b - 1) // 2, b - 1, b + 5], 0, 95)
                append(
                    rows,
                    info,
                    video,
                    pos,
                    view,
                    name,
                    a,
                    b - 1,
                    *flags[:, a:b],
                    a == 0 or b == 96,
                )
        del video
    save(rows, info, out, "fresh")


def main():
    p = argparse.ArgumentParser()
    for key in ["archive", "root", "proof"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    out = a.root / "events"
    out.mkdir(exist_ok=True)
    previous(a.archive, out)
    fresh(a.root, a.proof, out)


if __name__ == "__main__":
    main()
