"""Paired readout of the committed 8-tick and 16-tick cuts, then encode and score."""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from inputs import ROOT, cases, digest

from .cut_codec import digest as signature
from .cut_codec import frames
from .rigid import FacePath
from .tangent import HELD

STUDIES = ("cutpath", "cutlate")
FAST = ROOT.name in {"planar", "planarwire", "planarwire-sc"}
VARIANTS = ("stepPose",) if FAST else ("bend", "position", "hybrid")
RAW = "planar" if FAST else "localpose"
CODED = "planarwire" if FAST else "pathwire"


def save(x):
    name = signature(x)
    np.save(ROOT / (name + ".npy"), x, allow_pickle=False)
    return name


def append(row):
    with (ROOT / "checks.jsonl").open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def read(job, file="checks"):
    src = ROOT.parent / job
    lines = (src / (file + ".jsonl")).read_text().splitlines()
    if len(lines) != json.loads((src / "complete.json").read_text())["rows"]:
        raise ValueError("Incomplete measurements")
    return list(map(json.loads, lines))


def render_pairs(pool):
    import cv2

    cv2.setNumThreads(1)
    coords = json.loads((ROOT.parent / "regions" / "regions.json").read_text())
    folder = Path(__file__).resolve().parents[3] / "realtime" / "demo-avatars"
    rng = random.Random(1818)
    count = 0
    known = (
        {
            (s["key"], s["phase"], s["index"]): s
            for s in read("localpose")
            if s["method"] == "hybrid"
        }
        if FAST
        else {}
    )
    for job in STUDIES:
        src = ROOT.parent / job
        for r in read(job, "trials"):
            who = r["key"][-6:]
            if coords[who]["sha"] != digest(folder / (who + ".png")):
                raise ValueError("Wrong portrait calibration")
            region = coords[who]["region"]
            methods = {m["method"]: m for m in r["methods"]}
            if FAST:
                time_comparison(
                    r,
                    known[r["key"], r["phase"], r["index"]],
                    src,
                    pool,
                    FacePath(region),
                    rng,
                )
            for method in rng.sample(VARIANTS, len(VARIANTS)):
                base = {"hybrid": "lipPath", "stepPose": "smallSlope"}.get(
                    method, "repair"
                )
                reference = methods[base]
                x = frames(src, reference["raw"])
                head = FacePath(region, velocity=0 if method == "bend" else 4)
                y = x.copy()
                info = {}
                for start, end in ((8, 16), (16, 32)):
                    begin = time.perf_counter()
                    pictures, size, valid = head.apply(
                        y[start - 2 : start], x[start:end], pool=pool
                    )
                    info.update(
                        {
                            f"service{start}": (time.perf_counter() - begin) * 1e3,
                            f"moved{start}": size,
                            f"ok{start}": valid,
                        }
                    )
                    y[start:end] = pictures
                keep = np.r_[0:8, 13:16, 21:32]
                if not np.array_equal(x[keep], y[keep]) or signature(
                    y[:8]
                ) != signature(x[:8]):
                    raise ValueError("Moved a locked picture")
                append(
                    {
                        **{k: r[k] for k in ("key", "index", "tick", "phase")},
                        "job": job,
                        "method": method,
                        "raw": save(y),
                        "original": reference["raw"],
                        "wire_control": reference["wire"],
                        "suffix": reference["elapsed"],
                        "preserved": True,
                        **info,
                    }
                )
                count += 1
    return count


def time_comparison(r, known, src, pool, head, rng):
    x = frames(src, known["original"])
    expected = frames(ROOT.parent / "localpose", known["raw"])
    for repeat in range(3):
        for label in rng.sample(("interleaved", "planar"), 2):
            for start, end in [(8, 16), (16, 32)]:
                before = time.perf_counter()
                y, size, valid = head.apply(
                    x[start - 2 : start],
                    x[start:end],
                    pool=pool if label == "planar" else None,
                )
                ms = 1e3 * (time.perf_counter() - before)
                if not np.array_equal(y, expected[start:end]):
                    raise ValueError("Changed trajectory in CPU optimization")
                with (ROOT / "timings.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            {
                                **{k: r[k] for k in ("key", "phase", "index")},
                                "method": label,
                                "repeat": repeat,
                                "tick": start,
                                "active": size >= 1 / 32,
                                "ok": valid,
                                "ms": ms,
                                "exact": True,
                            }
                        ),
                        file=f,
                    )


def compute():
    if not FAST:
        return render_pairs(None)
    with ThreadPoolExecutor(max_workers=5) as pool:
        return render_pairs(pool)


def code():
    from video_codec import encode

    from phase2.codec_probe import decoded

    def encode_both(x):
        bits = encode(x[:16], True) + encode(x[16:], True)
        return np.stack(list(decoded(bits))), len(bits)

    count = 0
    for r in read(RAW):
        x = frames(ROOT.parent / RAW, r["raw"])
        src = ROOT.parent / r["job"]
        y = frames(src, r["original"])
        ref, _ = encode_both(y)
        replay, size = encode_both(x)
        if signature(ref) != r["wire_control"] or not np.array_equal(
            replay[:8], ref[:8]
        ):
            raise ValueError("Mismatched control or committed stream")
        append({**r, "wire": save(replay), "size": size, "reproduced": True})
        count += 1
    return count


def score_all():
    import mediapipe as mp

    from .cut_score import changes, movie

    earlier = {d["key"]: d for d in cases()}
    later = {
        key[:-6] + who: d for (key, d), who in zip(earlier.items(), HELD, strict=True)
    }
    count = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg,
    ):
        for r in read(CODED):
            late = r["job"] == "cutlate"
            offset = 32 + r["phase"] if late else 32 - r["phase"]
            for kind, source in (("raw", RAW), ("wire", CODED)):
                x = frames(ROOT.parent / source, r[kind])
                metrics = changes(
                    x, offset, mesh, seg, path=True, allow_missing_torso=late
                )
                info = {
                    k: v
                    for k, v in r.items()
                    if k not in ("wire_control", "original", "raw", "wire")
                }
                append({**info, **metrics, "panel": kind})
                count += 1
                if kind == "wire" and r["method"] in ("position", "stepPose"):
                    d = (later if late else earlier)[r["key"]]
                    src = ROOT.parent / r["job"]
                    c = frames(src, r["wire_control"])
                    match = next(
                        s
                        for s in read(r["job"], "trials")
                        if all(s[k] == r[k] for k in ("key", "index", "phase"))
                    )
                    other = next(
                        m for m in match["methods"] if m["method"] == "lipPath"
                    )
                    movie(r, d, [c, frames(src, other["wire"]), x], offset)
            if count % 48 == 0:
                print(count, flush=True)
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("render", "encode", "score"))
    method = p.parse_args().method
    n = {"render": compute, "encode": code, "score": score_all}[method]()
    if n != len(STUDIES) * 32 * len(VARIANTS) * (2 if method == "score" else 1):
        raise ValueError("Missing renders")
    (ROOT / "complete.json").write_text(json.dumps({"rows": n}))
