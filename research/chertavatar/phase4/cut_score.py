"""Measure already issued and replaceable frames separately, before and after coding."""

import argparse
import json
from tempfile import NamedTemporaryFile

import cv2
import mediapipe as mp
import numpy as np
import score
from inputs import ASSETS, ROOT, cases

from phase3.score_review import write

from . import suffix_anchor
from .tangent import CONFIRM, CONFIRM_JOBS, LATE_JOBS, TRAJECTORY


def follow_detail(x, data):
    # Same fixed face box on the final committed picture for all arms.
    face = next(f for t, f, _ in data if t == 7)
    if face is None:
        raise ValueError("Face missing before cut")
    u, v, _, w = face[:4]
    roi = np.s_[
        max(0, round(v - w * 0.48)) : min(384, round(v + w * 0.42)),
        max(0, round(u - w * 0.44)) : min(512, round(u + w * 0.44)),
    ]
    detail = []
    length = 0.0
    for t, _, flow in data:
        if not 8 <= t <= 22:
            continue
        g = cv2.cvtColor(x[t][roi], cv2.COLOR_RGB2GRAY)
        dx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        detail.append(cv2.magnitude(dx, dy).mean())
        length += np.linalg.norm(flow[2][:2])
    return {
        "total_move": length,
        "detail": float(np.mean(detail)),
        "softest": float(min(detail)),
    }


def changes(
    x,
    offset,
    mesh,
    segment,
    *,
    spatial=False,
    path=False,
    allow_missing_torso=False,
    dense=False,
):
    data = score.measure(x, mesh, segment, offset)
    openings = np.full(32, np.nan)
    edges = {}
    prev = None
    for t, face, flow in data:
        if face:
            openings[t] = face[4]
        if t in (8, 16):
            scale = t - prev
            a, b = (
                cv2.cvtColor(x[i], cv2.COLOR_RGB2GRAY).astype(np.float64)
                for i in (prev, t)
            )
            if not flow[2] or (not any(flow[:2]) and not allow_missing_torso):
                raise ValueError("Missing face or both shoulders")
            d = [np.linalg.norm(f[:2]) / scale if f else None for f in flow]
            edges.update(
                {
                    f"head{t}": d[2],
                    # A tight crop can exclude both shoulders. Keep the
                    # face and flag this observation for exclusion from
                    # the paired torso comparison only.
                    f"torso{t}": np.mean([v for v in d[:2] if v is not None])
                    if any(flow[:2])
                    else -1.0,
                    f"change{t}": np.abs(a - b).mean() / scale,
                    f"flash{t}": abs(a.mean() - b.mean()) / scale,
                }
            )
        prev = t
    for t in np.flatnonzero(np.isnan(openings)):
        openings[t] = score.mouth_ratio(mesh, x[t])
    if not np.isfinite(openings).all() or len(edges) != 8:
        raise ValueError("Incomplete observation")
    if dense:
        from . import torso

        # The measured join times use the same 24 FPS clock as the
        # principal panel. Neither render nor codec sees this input.
        for t, _, _, counts, speed in torso.measure(x, mesh, segment, offset):
            if t in (8, 16):
                edges[f"dense{t}"] = speed if speed is not None else -1.0
                edges[f"support{t}"] = min(counts)
    if spatial or path:
        from .tangent import follow_through

        edges.update(follow_through(data))
        if path:
            edges.update(follow_detail(x, data))
    return {
        **edges,
        "prior": openings[:8].mean(),
        "after": openings[8:16].mean(),
        "returning": openings[16:].mean(),
        "max_open": openings[8:].max(),
    }


def movie(record, data, methods, offset):
    # Keep only already played audio, with silence from the edited boundary.
    source = ASSETS / "continuous" / data["source"] / "recorded.pcm"
    a = np.fromfile(source, dtype="<i2")
    start = (record["tick"] - data["offset"]) * 1920
    clip = np.zeros(32 * 1920, dtype="<i2")
    clip[: 8 * 1920] = a[start : start + 8 * 1920]
    name = f"{record['key']}-{record['index']}-{record['phase']}.mp4"
    with NamedTemporaryFile(suffix=".pcm", dir=ROOT) as pcm:
        pcm.write(clip.tobytes())
        pcm.flush()
        write(
            ROOT / name,
            np.concatenate(methods, axis=2),
            {"offset": offset},
            pcm.name,
            cover=False,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job")
    src = ROOT.parent / p.parse_args().job
    inputs = {d["key"]: d for d in cases()}
    fork = src.name == "cutcodec"
    path = src.name in ("cutpath", "cutlate", *CONFIRM_JOBS, *suffix_anchor.JOBS)
    if src.name in LATE_JOBS:
        from .tangent import HELD

        inputs = {
            label[:-6] + who: d
            for (label, d), who in zip(inputs.items(), HELD, strict=True)
        }
    trials = score.rows(src / ("recoded.jsonl" if fork else "trials.jsonl"))
    if len(trials) != json.loads((src / "complete.json").read_text())["rows"]:
        raise ValueError("Incomplete branch test")
    n = 0
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as segment,
    ):
        for r in trials:
            offset = 32 - r["phase"]
            if src.name in LATE_JOBS and r["phase"] == 16:
                offset = 48
            if fork:
                from .cut_codec import frames

                row = r.copy()
                x = frames(src, row.pop("wire"))
                metrics = changes(x, offset, mesh, segment)
                score.append("observations.jsonl", {**row, **metrics})
                n += 1
                if n % 16 == 0:
                    print(n, flush=True)
                continue
            views = []
            for m in r["methods"]:
                for kind in ("raw", "wire"):
                    a = np.load(src / (m[kind] + ".npy"), allow_pickle=False)
                    if a.shape != (32, 384, 512, 3) or score.sha(a) != m[kind]:
                        raise ValueError("Picture digest mismatch")
                    if kind == "wire":
                        views.append(a)
                    score.append(
                        "observations.jsonl",
                        {
                            "key": r["key"],
                            "index": r["index"],
                            "phase": r["phase"],
                            "method": m["method"],
                            "panel": kind,
                            "tick": r["tick"],
                            "split": m["split"],
                            "whole": m["whole"],
                            **changes(
                                a,
                                offset,
                                mesh,
                                segment,
                                spatial=src.name == "cutlocal",
                                path=path,
                                allow_missing_torso=src.name in LATE_JOBS,
                                dense=src.name in suffix_anchor.MIXED,
                            ),
                        },
                    )
                    n += 1
            if any(not np.array_equal(views[0][:8], v[:8]) for v in views[1:]):
                raise ValueError("Changed committed prefix")
            if src.name == "cutmotion":
                # Keep the placebo arms out of the review. Only they replay
                # the old instruction or waveform after the cut.
                if [m["method"] for m in r["methods"]] != [
                    "original",
                    "repair",
                    "sameAudio",
                    "sameCue",
                    "slope",
                    "halfSlope",
                ]:
                    raise ValueError("Unknown edit arms")
                views = [views[0], views[1], views[-1]]
            if src.name == "cutlocal":
                if [m["method"] for m in r["methods"]] != [
                    "original",
                    "repair",
                    "halfSlope",
                    "quarterSlope",
                    "aboveSlope",
                    "smallSlope",
                    "lipFree",
                ]:
                    raise ValueError("Unrecognized spatial edit")
                views = [
                    views[1],
                    views[2],
                    views[-1],
                ]
            if path:
                arms = CONFIRM if src.name in CONFIRM_JOBS else TRAJECTORY
                if src.name in suffix_anchor.JOBS:
                    arms = (
                        suffix_anchor.COMBINED
                        if src.name in suffix_anchor.MIXED
                        else suffix_anchor.ARMS
                    )
                if tuple(m["method"] for m in r["methods"]) != arms:
                    raise ValueError("Unknown trajectory")
                views = [
                    views[1],
                    views[-2] if src.name in CONFIRM_JOBS else views[2],
                    views[-1],
                ]
            movie(r, inputs[r["key"]], views, offset)
            print(n, r["key"], r["phase"], flush=True)
    (ROOT / "complete.json").write_text(json.dumps({"rows": n}))


if __name__ == "__main__":
    main()
