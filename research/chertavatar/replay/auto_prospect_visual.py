"""Private stills and scene-relative measurements from original display cadence."""

import json
import sys
import time

import cv2
import numpy as np
import score
from auto_display import Stabilizer
from inputs import ROOT


def image(folder, digest):
    name = digest + ".npy"
    path = folder / name
    if not path.exists():
        path = folder.parent / "a14fade" / name
    a = np.load(path, allow_pickle=False)
    assert score.sha(a) == digest
    return a


def panel(folder, rows, arm, start, resume):
    # Select event times using only the control, so rows compare the same frames.
    control = [row for row in rows if row["arm"] == "control" and row["i"] < resume]
    deepest = min(
        (y, r["i"], tick)
        for r in control
        for tick, y in zip(r["ticks"], r["luma"], strict=True)
    )
    alert = next((r["i"] for r in rows if r["arm"] == "stable" and r["alarm"]), None)
    near = (start + resume) // 2 if alert is None else min(alert + 1, resume - 1)
    keys = [
        (start, 0),
        (near, 0),
        (deepest[1], deepest[2]),
        (resume - 1, 28),
        (resume, 7),
        (resume, 17),
    ]
    data = {row["i"]: row for row in rows if row["arm"] == arm}
    samples = []
    for i, k in keys:
        row = data[i]
        t = min(row["ticks"], key=lambda j: abs(j - k))
        rgb = image(folder, row["digest"])[t]
        reduced = cv2.resize(rgb, (240, 180), interpolation=cv2.INTER_AREA)
        banner = np.full((26, 240, 3), 24, dtype=np.uint8)
        cv2.putText(
            banner,
            f"{arm}   {((i - start) * 32 + t) / 25:.2f}s",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (239, 236, 225),
            1,
            cv2.LINE_AA,
        )
        samples.append(np.vstack([reduced, banner]))
    return np.hstack(samples)


def inspect(folder, rows, start, resume):
    screen = Stabilizer(smooth=True)
    old = None
    for r in rows:
        if r["arm"] != "stable":
            continue
        frames = image(folder, r["digest"])
        for t in r["ticks"]:
            k = (r["i"] - start) * 32 + t
            x = frames[t]
            y = screen(x, (k - old) / 25 if old is not None else 0.04)
            old = k
            vals = []
            for rgb in (x, y):
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                p5, p95 = np.percentile(gray[::4, ::4], [5, 95])
                vals.extend((float(gray.mean()), float(p95 - p5)))
            score.append(
                "screen.jsonl",
                {
                    "who": r["who"],
                    "k": k,
                    "silence": r["i"] < resume,
                    "raw": vals[0],
                    "contrast": vals[1],
                    "adjusted": vals[2],
                    "adj_contrast": vals[3],
                },
            )
        assert score.sha(frames) == r["digest"]


def main(name):
    job = ROOT.parent / name
    sc = ROOT.parent / (name + "-sc")
    for who, _, _, start, resume in json.loads((job / "protocol.json").read_text())[
        "runs"
    ]:
        while not (sc / (who + ".json")).exists():
            if (job.parent.parent / "auto14" / (sc.name + ".exit")).exists():
                raise RuntimeError("scoring interrupted")
            time.sleep(2)
        rows = [
            r
            for r in (
                json.loads(s)
                for s in (sc / "tracks.jsonl").read_text().splitlines(keepends=True)
                if s.endswith("\n")
            )
            if r["who"] == who
        ]
        sheet = np.vstack(
            [
                panel(job, rows, arm, start, resume)
                for arm in ("control", "early", "stable")
            ]
        )
        assert cv2.imwrite(str(ROOT / (who + ".jpg")), sheet[:, :, ::-1])
        inspect(job, rows, start, resume)
        print(who)
    (ROOT / "complete.json").write_text(json.dumps({"release": False}))


if __name__ == "__main__":
    main(sys.argv[1])
