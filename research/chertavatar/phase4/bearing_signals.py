"""Private, paired landmarks with two reference choices."""

import hashlib
import json

import numpy as np

from phase3.axis_design import CONFIRM

VIEWS = ("straight", "mirrored")


def select(warm, method):
    """No decisions depend on the output trajectory that follows warm-up."""
    if method == "single":
        return warm[-1]
    if method == "photo":
        return warm[0]
    if method != "median":
        raise ValueError("Invalid opening")
    ref = {}
    for name in VIEWS:
        valid = [v[name] for v in warm[1:] if v[name] and v[name]["lid"] >= 0.12]
        if len(valid) < 4:
            raise ValueError("Fewer than four usable calibration images")
        ref[name] = {
            k: np.median([a[k] for a in valid], axis=0)
            for k in ("eyes", "turn", "centers", "lid")
        }
    return ref


def references(root, job):
    path = root / "firsteyes"
    meta = json.loads((path / "complete.json").read_text())
    f = path / f"{job}.jsonl"
    if not (
        meta["frames"] == 9 * len(CONFIRM)
        and hashlib.sha256(f.read_bytes()).hexdigest() == meta["sources"][job]
    ):
        raise ValueError("Opening changed")
    refs = [json.loads(s) for s in f.read_text().splitlines()]
    if [(r["i"], r["j"]) for r in refs] != [(-2, -1), *[(-1, j) for j in range(8)]]:
        raise ValueError("Missing reference")
    return refs


def angles(measured, reference):
    """Signed coordinates in a local frame. Omit blinks from both views."""
    if measured is None or reference is None:
        return np.full(6, np.nan)
    gaze = np.subtract(measured["eyes"], reference["eyes"])
    if min(measured["lid"], reference["lid"]) < 0.12:
        gaze[:] = np.nan
    return np.r_[
        gaze,
        np.subtract(measured["turn"], reference["turn"]),
        measured["gap"],
        measured["lid"],
    ]


def samples(root, job):
    src = root / "bearing"
    meta = json.loads((src / "complete.json").read_text())
    if (
        meta["release"]
        or meta["frames"] != 1921 * len(CONFIRM)
        or set(meta["sources"]) != set(CONFIRM)
    ):
        raise ValueError("Incomplete paired measurements")
    file = src / (job + ".jsonl")
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["sources"][job]:
        raise ValueError("Unexpected landmark file")
    ref, *all_frames = [json.loads(s) for s in file.read_text().splitlines()]
    if (ref["i"], ref["j"]) != (-1, -1) or [(r["i"], r["j"]) for r in all_frames] != [
        divmod(i, 8) for i in range(1920)
    ]:
        raise ValueError("Missing or unordered points")
    views = [
        np.stack([angles(m[side], ref[side]) for m in all_frames])
        for side in ["straight", "mirrored"]
    ]
    return views, ref, all_frames
