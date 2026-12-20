"""Measure the cut from the last recipient picture, including its head position.

A splice clearing a color alarm can still be an unacceptable transition.
"""

import argparse
import csv
import json

import numpy as np

from .follow_parts import manifest
from .follow_scope import rgb
from .landmarks import sample


def pixels(y, x):
    return float(np.abs(y.astype(float) - x).mean())


def compare(mesh, left, right):
    if left.shape != right.shape or left.shape != (32, 384, 512, 3):
        raise ValueError("Not an adjacent block pair")
    for flip in (0, 1):
        last = sample(mesh, left[-1], flip)
        for i in (0, 3, 7, 15):
            seen = sample(mesh, right[i], flip)
            ok = int(last["ok"] and seen["ok"])
            entry = {
                "mirror": flip,
                "ticks": i + 1,
                "valid": ok,
                "change": pixels(left[-1], right[i]),
            }
            if ok:
                entry.update(
                    head_px=float(
                        np.hypot(last["cx"] - seen["cx"], last["cy"] - seen["cy"])
                    ),
                    yaw_change=abs(last["yaw"] - seen["yaw"]),
                    mouth_change=abs(last["gape"] - seen["gape"]),
                )
            yield entry


def main():
    import cv2
    import mediapipe
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("trials", nargs="+")
    p.add_argument("--parts")
    cfg = p.parse_args()
    base = {}
    for job in cfg.trials:
        src = ROOT.parent / job
        key = json.loads((src / "protocol.json").read_text())["portrait"]
        if key in base:
            raise ValueError("Multiple references")
        base[key] = (src, manifest(src / "decodes.jsonl"))
    tasks = []
    for key, (source, rows) in base.items():
        tasks.extend(
            (key, source, r, "full", r["arm"]) for r in rows if r.get("step") == 0
        )
    if cfg.parts:
        path = ROOT.parent / cfg.parts
        for row in manifest(path / "decodes.jsonl"):
            if row.get("step") == 0:
                who, kind, arm = row["arm"].split("-", 2)
                tasks.append((who, path, row, kind, arm))
    output = []
    cache = {}
    cv2.setNumThreads(1)
    with mediapipe.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for key, src, row, component, arm in tasks:
            role, trigger = arm.split("-")
            start = row["i"]
            if start != row["recipient"]:
                raise ValueError("Not the first frame")
            folder, records = base[key]
            if (key, start) not in cache:
                (prev,) = [
                    r for r in records if r["i"] == start - 1 and r["arm"] == "plain"
                ]
                cache[key, start] = rgb(folder, prev)
            original = cache[key, start]
            active = rgb(src, row)
            for d in compare(mesh, original, active):
                output.append(
                    dict(
                        portrait=key,
                        boundary=int(trigger),
                        arm=role,
                        component=component,
                        recipient=start,
                        donor=row["source"],
                        **d,
                    )
                )
    with (ROOT / "transitions.csv").open("x", newline="") as f:
        wr = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in output for k in r))
        )
        wr.writeheader()
        wr.writerows(output)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "tests": len(tasks),
                "rows": len(output),
                "ok": sum(a["valid"] for a in output),
            }
        )
    )


if __name__ == "__main__":
    main()
