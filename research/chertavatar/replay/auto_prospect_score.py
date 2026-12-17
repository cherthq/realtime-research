"""Measure unfiltered displayed frames. Can follow a running prospective job."""

import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ASSETS, ROOT


def ticks(i):
    return [t for t in range(32) if (89 + i * 32 + t) % 25 != 24]


def sources(src, who, start, resume):
    # Read only once the renderer has marked the whole portrait complete.
    while not (src / (who + ".json")).exists():
        if (src.parent.parent / "auto14" / (src.name + ".exit")).exists():
            raise RuntimeError("render ended before " + who)
        time.sleep(2)
    wanted = []
    for line in (src / "blocks.jsonl").read_text().splitlines(keepends=True):
        if line.endswith("\n"):
            r = json.loads(line)
            if r["who"] == who and r["i"] >= start - 1:
                wanted.append((src, r))
    if start == 200:
        old = src.parent / "a14fade"
        control = {r["i"]: r["digest"] for _, r in wanted if r["arm"] == "control"}
        for r in score.rows(old / "blocks.jsonl"):
            if r["who"] == who:
                if r["arm"] == "control":
                    assert r["digest"] == control[r["i"]]
                if r["arm"] == "early":
                    wanted.append((old, r))
        # Reuse the matched block preceding the archived fork.
        assert len(control) == 61
        row = next(r for _, r in wanted if r["i"] == 199 and r["arm"] == "control")
        wanted.append((src, {**row, "arm": "early"}))
    for arm in ("control", "early", "stable"):
        assert sorted(r["i"] for _, r in wanted if r["arm"] == arm) == list(
            range(start - 1, resume + 10)
        )
    return sorted(wanted, key=lambda x: x[1]["i"])


def measure(mesh, src, who, start, resume):
    print("waiting for", who)
    previous = {}
    count = 0
    cache = {}
    for source, r in sources(src, who, start, resume):
        i, arm, digest = r["i"], r["arm"], r["digest"]
        if digest not in cache:
            rgb = np.load(source / (digest + ".npy"), allow_pickle=False)
            assert score.sha(rgb) == digest
            ids = ticks(i)
            gaps = [score.mouth_ratio(mesh, rgb[t]) for t in ids]
            within = max(
                cv2.absdiff(rgb[j], rgb[k]).mean() / (k - j)
                for j, k in itertools.pairwise(ids)
            )
            cache[digest] = (rgb[ids[0]].copy(), rgb[ids[-1]].copy(), gaps, within)
            if len(cache) > 6:
                del cache[next(iter(cache))]
            count += 1
        first, last, gaps, within = cache[digest]
        if i >= start:
            ids = ticks(i)
            seam = cv2.absdiff(previous[arm], first).mean() / (
                32 + ids[0] - ticks(i - 1)[-1]
            )
            score.append(
                "tracks.jsonl",
                {
                    "who": who,
                    "i": i,
                    "arm": arm,
                    "digest": digest,
                    "alarm": r["alarm"],
                    "ticks": ids,
                    "gaps": gaps,
                    "seam": seam,
                    "within": within,
                    "luma": [r["luma"][t] for t in ids],
                    "ms": r["ms"],
                },
            )
        previous[arm] = last
    print("scored", who, count)
    return count


def main(src):
    protocol = json.loads((src / "protocol.json").read_text())
    pcm = np.fromfile(ASSETS / "drift.pcm", dtype="<i2", count=160 * 1920).reshape(
        160, -1
    )
    active = np.mean((pcm / 32768.0) ** 2, axis=1) > 10**-4.6
    assert active.any()
    meta = {"first_active_tick": int(np.flatnonzero(active)[0]), "counts": {}}
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for who, _, _, start, resume in protocol["runs"]:
            assert resume % 5 == 0
            meta["counts"][who] = measure(mesh, src, who, start, resume)
            (ROOT / (who + ".json")).write_text(json.dumps(meta))
    (ROOT / "complete.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main(ROOT.parent / Path(sys.argv[1]).name)
