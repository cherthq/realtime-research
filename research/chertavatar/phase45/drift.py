"""Read every scheduled checkpoint and compare repeated phases within a session."""

import argparse
import csv
import hashlib
import json

import numpy as np

from .horizon import CHECKS, CYCLE, audio, count, sample
from .landmarks import sample as landmark


def validate(src):
    config = json.loads((src / "protocol.json").read_text())
    summary = json.loads((src / "complete.json").read_text())
    n = count(config["seconds"])
    blocks = [json.loads(r) for r in (src / "blocks.jsonl").read_text().splitlines()]
    if config["blocks"] != n or summary["samples"] != n or len(blocks) != n:
        raise ValueError("Incomplete time series")
    if (
        hashlib.sha256(audio(n, config.get("mixture", False)).tobytes()).hexdigest()
        != config["pcm"]
    ):
        raise ValueError("Unmatched sound")
    if sum(len(sample(i, n)) for i in range(n)) != summary["selected"]:
        raise ValueError("Invalid sample count")
    for i, r in enumerate(blocks):
        if (r["i"], r["phase"], r["clock"]) != (
            i,
            i % CYCLE,
            (89 + (i + 1) * 32) * 1920,
        ):
            raise ValueError("Broken clock")
    return config, summary, blocks


def extract(src, config, blocks, encode):
    import cv2
    import mediapipe as mp
    from inputs import ROOT

    from phase3.score_features import crop, reference

    geos = json.loads((ROOT.parent / "regions" / "regions.json").read_text())
    who = config["portrait"]
    region = geos[who]["region"]
    ref = reference(who, geos)
    initial = np.load(src / "start.npy", allow_pickle=False)
    init = encode([crop(i, region) for i in initial])
    base = encode([crop(ref, region)])[0]
    vec = init.mean(axis=0)
    vec /= np.linalg.norm(vec)
    first_cycle = {}
    total = []
    buf = []
    stack = []

    def store():
        if not buf:
            return
        z = encode(buf)
        for r, q in zip(stack, z, strict=True):
            # Same phase and frame index in the first loop. Excerpts can
            # contain extra images and are excluded from the phase comparison.
            phase = (r["i"] % CYCLE, r["j"])
            if r["i"] < CYCLE:
                first_cycle[phase] = q
            r.update(
                photo=float(base @ q),
                warm=float(vec @ q),
                same=float(first_cycle[phase] @ q) if phase in first_cycle else None,
            )
            total.append(r)
        buf.clear()
        stack.clear()

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for i, block in enumerate(blocks):
            frames = np.load(src / f"sample-{i}.npy", allow_pickle=False)
            if hashlib.sha256(frames.tobytes()).hexdigest() != block["sampled"]:
                raise ValueError("Hash mismatch")
            for j, y in zip(sample(i, len(blocks)), frames, strict=True):
                a = landmark(mesh, y, False)
                im = crop(y, region)
                gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                buf.append(im)
                stack.append(
                    dict(
                        job=src.name,
                        key=who,
                        i=i,
                        j=int(j),
                        t=(i * 32 + int(j) + 1) / 25,
                        luma=gray.mean(),
                        detail=cv2.Laplacian(gray, cv2.CV_32F).std().item(),
                        **a,
                    )
                )
                if len(buf) >= 32:
                    store()
            if i % 200 == 0:
                print(src.name, i, len(total))
        store()
    return total


def section(config, summary, blocks, rows):
    def stat(key, q=50, selected=None):
        vals = [
            r[key]
            for r in (rows if selected is None else selected)
            if r.get(key) is not None
        ]
        return float(np.percentile(vals, q)) if vals else None

    ms = np.array([[r[k] for k in ("front", "back", "ms")] for r in blocks])
    memory = (
        np.array([[r["active"], r["reserved"]] for r in blocks], dtype=float) / 2**30
    )
    active = memory[min(20, len(blocks) // 4) :, 0]
    carry = ms[:, 0:2] if config["mode"] == "fast" else ms[:, 2:]
    result = {
        "job": rows[0]["job"],
        "key": config["portrait"],
        "seconds": config["seconds"],
        "steps": config["steps"],
        "mode": config["mode"],
        "style": int(config["style"]),
        "frames": len(rows),
        "unique": summary["unique"],
        "frozen": summary["frozen"],
        "monitored_blocks": len(ms),
        "hits": int((carry > (640 if config["mode"] == "fast" else 1280)).sum()),
        "median": np.median(ms[:, 2]),
        "p95": np.percentile(ms[:, 2], 95),
        "p99": np.percentile(ms[:, 2], 99),
        "front95": np.percentile(ms[:, 0], 95),
        "back95": np.percentile(ms[:, 1], 95),
        "used_max": memory[:, 0].max(),
        "reserved_max": memory[:, 1].max(),
        "growth_gib": np.median(active[-8:]) - np.median(active[:8]),
    }
    light = np.array([r["light"] for r in blocks]).ravel()
    move = np.array([r["move"] for r in blocks]).ravel()
    result.update(
        light_step95=np.percentile(abs(np.diff(light)), 95),
        motion95=np.percentile(move, 95),
    )
    out = []
    for t in (5, *CHECKS):
        if t > config["seconds"]:
            continue
        at = [r for r in rows if t - 5 < r["t"] <= t]
        if len(at) < 120:
            raise ValueError("Missing dense sample")
        # Ratio to the same phase of the repeating waveform, not the first utterance.
        matched = [r for r in at if r["j"] % 8 == 2]
        first = {
            ((r["i"] % CYCLE), r["j"]): r
            for r in rows
            if r["i"] < CYCLE and r["j"] % 8 == 2
        }
        for k in ["photo", "warm", "luma", "detail", "cx", "cy", "size", "gape"]:
            for r in matched:
                base = first[(r["i"] % CYCLE, r["j"])]
                if k in base and k in r:
                    r["d" + k] = r[k] - base[k]
        measures = {
            k: stat(k, selected=at)
            for k in (
                "photo",
                "warm",
                "luma",
                "detail",
                "cx",
                "cy",
                "size",
                "gape",
                "left",
                "right",
            )
        }
        drift = {
            k: stat(k, selected=matched)
            for k in (
                "same",
                "dphoto",
                "dwarm",
                "dluma",
                "ddetail",
                "dcx",
                "dcy",
                "dsize",
                "dgape",
            )
        }
        out.append(
            dict(
                job=result["job"],
                portrait=result["key"],
                sec=t,
                observed=len(at),
                phase_matched=len(matched),
                face_hits=sum(r["ok"] for r in at),
                **measures,
                **drift,
            )
        )
    return result, out


def main():
    import cv2
    from inputs import ROOT

    from phase3.score_features import encoder

    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    report = []
    marks = []
    encode = encoder()

    def write(path, records):
        with path.open("x", newline="") as fp:
            w = csv.DictWriter(
                fp, fieldnames=sorted(set().union(*(set(r) for r in records)))
            )
            w.writeheader()
            w.writerows(records)

    for job in args.jobs:
        src = ROOT.parent / job
        config, done, blocks = validate(src)
        rows = extract(src, config, blocks, encode)
        summary, views = section(config, done, blocks, rows)
        write(ROOT / (job + ".csv"), rows)
        report.append(summary)
        marks.extend(views)
        print(summary)
    write(ROOT / "stability.csv", report)
    write(ROOT / "marks.csv", marks)
    (ROOT / "complete.json").write_text(
        json.dumps({"jobs": args.jobs, "views": len(marks)})
    )


if __name__ == "__main__":
    main()
