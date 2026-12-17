"""Offline automated checks on native RGB. See EXTERNAL.md for scope."""

import argparse
import hashlib
import json
from multiprocessing import get_context

import numpy as np

from .external import FS, panel, pcm, ticks
from .intervals import write


def read(src):
    meta = json.loads((src / "protocol.json").read_text())
    done = json.loads((src / "complete.json").read_text())
    asset = src.parent / meta["source"]
    items = panel(asset)
    if meta["pilot"]:
        items = items[:1]
    series = list(map(json.loads, (src / "blocks.jsonl").read_text().splitlines()))
    if (
        items != meta["roster"]
        or done["cases"] != len(items)
        or done["blocks"] != len(series)
    ):
        raise ValueError("Incomplete run")
    if [(z["key"], z["i"]) for z in series] != [
        (x["key"], i) for x in items for i in range((x["frames"] + 31) // 32)
    ]:
        raise ValueError("Broken order")
    for item in items:
        yield asset, item, [z for z in series if z["key"] == item["key"]]


def samples(src, item, blocks, face):
    keep, faces, quality = ticks(item)
    want = set(faces if face else quality)
    for i, r in enumerate(blocks):
        loc = keep[(keep >= 32 * i) & (keep < 32 * (i + 1))]
        subset = np.load(src / f"{item['key']}-{i}.npy", allow_pickle=False)
        if len(subset) != len(loc) or hashlib.sha256(subset).hexdigest() != r["saved"]:
            raise ValueError("Broken RGB sample")
        for t, im in zip(loc, subset, strict=True):
            if t in want:
                yield int(t), im


def envelope(x):
    energy = np.sqrt((x.astype(float).reshape(-1, FS) ** 2).mean(axis=1)) / 32768
    # A fixed -45 dBFS cutoff. No model-specific threshold or best gain.
    active = energy > 10 ** (-45 / 20)
    log = np.maximum(0, np.log10(np.maximum(energy, 1e-7)) + 2.25)
    return active, np.convolve(log, [0.25, 0.5, 0.25], mode="same")


def lag(gape, envelope, include):
    """Positive lag means geometry follows waveform. Match support across offsets."""
    t = np.flatnonzero(np.isfinite(gape) & include)
    t = t[(t >= 9) & (t < len(gape) - 9)]
    if len(t) < 24 or not np.std(gape[t]):
        return {}
    values = gape[t] - np.mean(gape[t])
    denom = np.linalg.norm(values)
    result = {}
    for offset in range(-9, 10):
        z = envelope[t - offset]
        v = z - z.mean()
        scale = denom * np.linalg.norm(v)
        if scale < 1e-9:
            return {}
        result[offset] = float(np.dot(values, v) / scale)
    return result


def scores(item, pcm_values, position, geom):
    n = item["frames"]
    active, wave = envelope(pcm_values)
    if len(active) != n or not np.any(active):
        raise ValueError("Missing survey audio")
    present = np.zeros(n, bool)
    present[position] = True
    gape = np.full(n, np.nan)
    eyes = np.full(n, np.nan)
    for t, row in zip(position, geom, strict=True):
        if row["ok"]:
            gape[t] = row["gape"]
            eyes[t] = (row["left"] + row["right"]) / 2
    use = np.isfinite(gape)
    padded = np.zeros(n, bool)
    events = []
    for a, b in item["spans"]:
        q, s = a // FS, (b + FS - 1) // FS
        zone = slice(max(0, q - 20), min(n, s + 20))
        padded[zone] = True
        events.append((q, s, zone))
    quiet = ~padded & present
    voiced = active & present

    def coverage(which):
        total = which.sum()
        return float(use[which].sum() / total) if total else 0

    label = dict(
        key=item["key"],
        frames=n,
        clips=len(events),
        ticks=len(position),
        coverage=coverage(present),
        voice_coverage=coverage(voiced),
        quiet_coverage=coverage(quiet),
        seen=0,
        clear=0,
        correlation=None,
        lag_ms=None,
        shifted_ms=None,
        gap_speech=None,
        gap_quiet=None,
        contrast=None,
        lid=None,
    )
    for q, s, zone in events:
        speech = use[q:s] & active[q:s]
        local = use[zone] & ~active[zone]
        lo = zone.start
        local[q - lo : s - lo] = False
        if (
            speech.sum() >= 5
            and local.sum() >= 8
            and speech.sum() >= 0.8 * voiced[q:s].sum()
        ):
            label["seen"] += 1
            # Opening has to exceed the 90th percentile outside the clip.
            if (
                np.percentile(gape[q:s][speech], 90)
                > np.percentile(gape[zone][local], 90) + 0.02
            ):
                label["clear"] += 1
    if min(label["coverage"], label["voice_coverage"], label["quiet_coverage"]) < 0.8:
        return label
    z = lag(gape, wave, padded)
    if z:
        # Delay the observed geometry by three ticks and refit on the same
        # time window. The finite search range can clip a boundary estimate.
        label["correlation"] = z[0]
        label["lag_ms"] = 40 * max(range(-6, 7), key=z.get)
        delayed = lag(np.r_[np.full(3, np.nan), gape[:-3]], wave, padded)
        if delayed:
            label["shifted_ms"] = 40 * max(range(-6, 7), key=delayed.get)
    label["gap_speech"] = float(np.median(gape[use & voiced]))
    label["gap_quiet"] = float(np.median(gape[use & quiet]))
    label["contrast"] = label["gap_speech"] - label["gap_quiet"]
    label["lid"] = float(np.median(eyes[use]))
    return label


def track(params):
    import cv2
    import mediapipe as mp
    from .landmarks import sample

    src, asset, item, blocks = params
    cv2.setNumThreads(1)
    pos, obs = [], []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for t, im in samples(src, item, blocks, True):
            pos.append(t)
            try:
                obs.append(sample(mesh, im, False))
            except cv2.error:
                obs.append({"ok": 0})
    return scores(item, pcm(asset, item), pos, obs)


def overall(src, inputs):
    from .quality import native

    calc = native()
    for _, item, blocks in inputs:
        values = []
        stack = []
        for _, image in samples(src, item, blocks, False):
            stack.append(image)
            if len(stack) == 16:
                values.extend(calc(None, np.stack(stack)))
                stack = []
        if stack:
            values.extend(calc(None, np.stack(stack)))
        if len(values) != 2 * (item["frames"] // 32) or not np.isfinite(values).all():
            raise ValueError("Incomplete quality panel")
        yield dict(key=item["key"], n=len(values), musiq=float(np.mean(values)))


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("measure", choices=["geometry", "iqa"])
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    src = ROOT.parent / a.job
    inputs = list(read(src))
    if a.measure == "geometry":
        with get_context("spawn").Pool(min(len(inputs), a.jobs)) as workers:
            result = list(workers.imap(track, [(src, *d) for d in inputs]))
    else:
        result = list(overall(src, inputs))
    if len(result) != len(inputs):
        raise ValueError("Missing outputs")
    write(ROOT / "cases.csv", result)
    (ROOT / "complete.json").write_text(
        json.dumps(dict(cases=len(result), job=a.job, measure=a.measure)) + "\n"
    )
    print(a.job, a.measure, len(result))


if __name__ == "__main__":
    main()
