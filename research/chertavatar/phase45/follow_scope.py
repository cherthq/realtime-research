"""Score the exploratory recent-state controls and inspect preceding blocks.

Read the ORIGINAL raw 25 Hz pixels. Publish only aggregate observations. The
contact sheets and the per-tick traces stay in the private trial directory.
"""

import argparse
import csv
import hashlib
import json

import numpy as np

from .follow_parts import manifest
from .follow_regions import measures, regions


def rgb(path, rec):
    img = np.load(path / rec["arm"] / f"{rec['i']}.npy", allow_pickle=False)
    if (
        img.shape != (32, 384, 512, 3)
        or img.dtype != np.uint8
        or hashlib.sha256(img.tobytes()).hexdigest() != rec["sha"]
    ):
        raise ValueError("Source digest mismatch")
    return img


def score(root, portrait, label, items):
    from PIL import Image, ImageDraw

    ordered = sorted(items, key=lambda pair: pair[1]["i"])
    start = ordered[0][1]["i"] * 32
    tracks = {key: [] for key in regions(portrait)}
    sha = hashlib.sha256()
    for j, (path, rec) in enumerate(ordered):
        if (rec["i"] * 32) != start + j * 32:
            raise ValueError("Not a dense roll")
        y = rgb(path, rec)
        sha.update(bytes.fromhex(rec["sha"]))
        for key, values in measures(y, portrait):
            tracks[key].append(values)
    series = {k: np.concatenate(v) for k, v in tracks.items()}
    with (root / (label + ".csv")).open("x", newline="") as fout:
        wr = csv.writer(fout)
        wr.writerow(["key", "arm", "clock", "area", "tick", "y", "cb", "cr", "green"])
        for area, track in series.items():
            wr.writerows(
                [
                    portrait,
                    label,
                    "raw",
                    area,
                    start + i,
                    *[round(float(v), 8) for v in row],
                ]
                for i, row in enumerate(track)
            )
    peaks = np.maximum(series["all"][:, 3], series["center"][:, 3])
    show = [0, int(peaks.argmax())]
    if label.endswith("-base"):
        for area, track in series.items():
            warm = track[:800, -1].max()
            ix = np.flatnonzero(track[:, 3] > warm + 0.005)
            if len(ix):
                show.extend(
                    [max(0, int(ix[0]) - 25), int(ix[0]), int(track[:, 3].argmax())]
                )
    else:
        show.append(len(peaks) - 1)
    show = sorted(set(show))
    sheet = Image.new("RGB", (512 * 3, 404 * ((len(show) + 2) // 3)), (14, 18, 31))
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(show):
        f, r = divmod(i, 32)
        x, y = j % 3 * 512, j // 3 * 404
        draw.text(
            (x + 4, y + 1),
            f"{label}  tick {start + i}  full/central max {peaks[i] * 100:.2f}%",
            fill="white",
        )
        sheet.paste(Image.fromarray(rgb(*ordered[f])[r]), (x, y + 20))
    sheet.save(root / (label + ".jpg"), quality=95, subsampling=0)
    return {
        "name": label,
        "frames": len(peaks),
        "peak": float(peaks.max()),
        "sha": None,
        "proof": sha.hexdigest(),
    }


def inspect_before(root, report, who, items):
    """Private sparse crops around the first qualifying pixel and patch trigger."""
    from PIL import Image, ImageDraw

    previous = json.loads((report / "complete.json").read_text())
    (record,) = (r for r in previous if r["name"] == who + "-base")
    ordered = sorted(items, key=lambda x: x[1]["i"])
    proof = hashlib.sha256(
        b"".join(bytes.fromhex(rec["sha"]) for _, rec in ordered)
    ).hexdigest()
    if record["proof"] != proof:
        raise ValueError("Scope input changed")
    with (report / (who + "-base.csv")).open() as f:
        timeline = list(csv.DictReader(f))
    for area in ["edge", "chair"] if who == "call04" else ["sleeve"]:
        rows = [r for r in timeline if r["area"] == area]
        if [int(r["tick"]) for r in rows] != list(range(len(ordered) * 32)):
            raise ValueError("Missing coverage")
        g = np.array([float(r["green"]) for r in rows])
        first = int(np.flatnonzero(g > 0)[0])
        trigger = int(np.flatnonzero(g > g[:800].max() + 0.005)[0])
        ticks = sorted(
            {
                0,
                *range(250, first - 450, 250),
                *range(first - 450, first - 100, 25),
                *range(first - 100, first + 30, 5),
                first - 1,
                first,
                trigger,
                int(g.argmax()),
            }
        )
        x, y, x2, y2 = regions(who)[area]
        w, h = x2 - x, y2 - y
        cols = 10
        sheet = Image.new(
            "RGB", (cols * (w + 1), ((len(ticks) + cols - 1) // cols) * (h + 19))
        )
        draw = ImageDraw.Draw(sheet)
        last = -1
        for j, tick in enumerate(ticks):
            i = tick // 32
            if last != i:
                block = rgb(*ordered[i])
                last = i
            u, v = (j % cols) * (w + 1), (j // cols) * (h + 19)
            draw.text(
                (u + 1, v + 1),
                str(tick),
                fill="yellow" if tick in [first, trigger] else "white",
            )
            sheet.paste(Image.fromarray(block[tick % 32, y:y2, x:x2]), (u, v + 18))
        name = who + "-" + area + ".png"
        sheet.save(root / name)
        yield {
            "portrait": who,
            "area": area,
            "ticks": ticks,
            "proof": proof,
            "first_positive": first,
            "first_trigger": trigger,
            "file": name,
            "sha": hashlib.sha256((root / name).read_bytes()).hexdigest(),
        }


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("original04")
    p.add_argument(
        "--onsets",
        help="Crop the measured areas on either side of the first green alarms",
    )
    a = p.parse_args()
    src = ROOT.parent / a.trial
    meta = json.loads((src / "protocol.json").read_text())
    trans = json.loads((src / "transfers.json").read_text())["arms"]
    items = manifest(src / "decodes.jsonl")
    report = []
    for label in [] if a.onsets else trans:
        matches = [(src, z) for z in items if z["arm"] == label]
        if len(matches) != 12:
            raise ValueError("Incomplete swap")
        report.append(score(ROOT, label[:6], label, matches))
    for who, n, paths in [
        ("call04", 318, [meta["study04"], a.original04]),
        ("call09", 235, [meta["study09"]]),
    ]:
        blocks = [(src, z) for z in items if z["arm"] == who + "-missing"]
        for name in paths:
            d = ROOT.parent / name
            cfg = json.loads((d / "complete.json").read_text())
            blocks.extend(
                (d, z)
                for z in manifest(d / "decodes.jsonl")
                if z["arm"] == "plain"
                and any(l <= z["i"] < r for l, r in cfg["windows"])
            )
        if len(blocks) != n:
            raise ValueError("Missing base blocks")
        if a.onsets:
            report.extend(inspect_before(ROOT, ROOT.parent / a.onsets, who, blocks))
        else:
            report.append(score(ROOT, who, who + "-base", blocks))
        print(who, "verified", len(blocks), flush=True)
    (ROOT / "complete.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
