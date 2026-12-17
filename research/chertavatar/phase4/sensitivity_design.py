"""Predeclared numerical sensitivity experiment on the frozen checkpoint."""

import numpy as np

from .studies import FOCUS_LAYERS

BUDGET = 31
SCREEN = ("case-1-call07", "case-1-call02")
ALL = -1
NULL = -2
PAIRED = -3
SITES = (*FOCUS_LAYERS, ALL, NULL, PAIRED)
STATS = ("rms", "mouth", "velocity", "latent")


def score(reference, probe, mask):
    if (
        reference.shape != (32, 384, 512, 3)
        or reference.shape != probe.shape
        or reference.dtype != np.uint8
        or probe.dtype != np.uint8
        or mask.shape != (12, 16)
        or np.count_nonzero(mask) != 9
    ):
        raise ValueError("Expect paired RGB blocks and the fixed mouth region")
    diff = probe.astype(np.float32) - reference
    rms = np.sqrt(np.mean(diff**2))
    region = diff.reshape(32, 12, 32, 16, 32, 3).transpose(1, 3, 0, 2, 4, 5)[mask > 0]
    mouth = np.sqrt(np.mean(region**2))
    # The derivative is the mismatch in motion of successive frames,
    # not the amount of useful motion in either the control or the treatment.
    speed = np.sqrt(np.mean(np.diff(diff, axis=0) ** 2))
    return {"rms": float(rms), "mouth": float(mouth), "velocity": float(speed)}


def ranked(entries):
    """Read only the two prescribed development starts, forcing both signs of rank."""
    cells = {}
    for x in entries:
        if x["key"] not in SCREEN or x["layer"] not in FOCUS_LAYERS:
            continue
        index = (x["key"], x["horizon"], x["layer"])
        if index in cells:
            raise ValueError("Duplicated intervention")
        cells[index] = [x[k] for k in STATS]
    if len(cells) != len(FOCUS_LAYERS) * len(SCREEN) * 2:
        raise ValueError("Incomplete sensitivity design")
    values = np.asarray(
        [
            [[cells[person, i, layer] for layer in FOCUS_LAYERS] for i in (0, 1)]
            for person in SCREEN
        ]
    )
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid susceptibility")
    # Balance the four units within each test. Every layer is ranked on
    # its worst relative perturbation across subjects, metrics and horizons.
    denom = np.median(values, axis=2, keepdims=True)
    if np.any(denom <= 0):
        raise ValueError("Insufficient nonzero perturbations")
    risk = np.max(values / denom, axis=(0, 1, 3))
    return [int(i) for _, i in sorted(zip(risk, FOCUS_LAYERS, strict=True))]


def choose(entries, *, reverse=False):
    order = ranked(entries)
    return tuple(sorted((order[::-1] if reverse else order)[:BUDGET]))


def selection(root):
    import json

    path = root / "sensitivity"
    done = json.loads((path / "complete.json").read_text())
    if (
        done["controls"] != 16
        or done["eager"]
        or done["thermal_us"] != {"SW": 0, "HW": 0}
        or done["blocks"] * 4 != done["replays"]
        or done["rows"] != 8 * 2 * len(SITES)
    ):
        raise ValueError("Incomplete intervention protocol")
    # Only design labels enter the rankings.
    items = [
        x
        for x in (
            json.loads(s) for s in (path / "response.jsonl").read_text().splitlines()
        )
        if x["key"] in SCREEN
    ]
    return {m: choose(items, reverse=m == "reverse") for m in ("protected", "reverse")}
