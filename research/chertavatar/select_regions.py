"""Measure pulse propagation and visible boundary changes on matched frames."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import mediapipe as mp

from pulse_regions import array, score


def boundaries(root, pair, blocks):
    # Use the same tick drop as the presentation mask. Normalize skipped intervals.
    rows = []
    for arm in blocks[0]:
        prev = None
        for i, block in enumerate(blocks):
            rgb = array(root, block[arm])
            for j, im in enumerate(rgb):
                t = 32 * i + j
                if (89 + t) % 25 == 24:
                    continue
                if prev is not None and (j <= 5 or j >= 27):
                    dt = t - prev[0]
                    delta = cv2.absdiff(im, prev[1]).mean() / dt
                    rows.append(
                        {"arm": arm, "pair": pair, "t": t, "dt": dt, "change": delta}
                    )
                prev = (t, im)
    return rows


def run(root):
    expected = {"joint", "bounded", "restore", "selective", "uniform"}
    protocol = root / "protocol.json"
    if protocol.exists():
        expected = set(json.loads(protocol.read_text())["arms"])
    assert {"joint", "bounded"} <= expected
    groups = {}
    for r in map(json.loads, (root / "blocks.jsonl").read_text().splitlines()):
        if r["panel"] == "pulse":
            block = groups.setdefault(r["pair"], [{} for _ in range(5)])[r["i"]]
            assert r["arm"] not in block
            block[r["arm"]] = r["digest"]
    assert len(groups) == 6
    regions = []
    seams = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for key, blocks in groups.items():
            for k, group in enumerate(blocks):
                assert set(group) == expected
                regions.extend(score(mesh, root, key, k, group, None))
            seams.extend(boundaries(root, key, blocks))
            print(key, flush=True)
    for file, rows in [("regions", regions), ("seams", seams)]:
        with (root / (file + ".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
