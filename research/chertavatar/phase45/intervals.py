"""Paired effect summaries. For each bootstrap draw resample entire portraits.

Effects generalize across the supplied ten reference images only. They do
not supply a new sample of speakers, utterances, machines or independent
ratings. Keep development and confirmation separate. No filtering by sign.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .design import DEVELOPMENT, TRANSFER

DEV = DEVELOPMENT

SEED = 20261217
DRAWS = 20000


def write(file, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("No matched samples")
    with Path(file).open("x", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(file):
    with Path(file).open(encoding="utf-8", newline="") as fp:
        yield from csv.DictReader(fp)


def bootstrap(matrix):
    """Rows are portrait clusters, columns are planned metric transforms."""
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) < 2:
        raise ValueError("Incomplete panel")
    estimate = np.median(x, axis=0)
    # Keep the two-image exploratory screen free of spurious interval precision.
    if len(x) < 5:
        return estimate, [None] * len(estimate), [None] * len(estimate)
    index = np.random.default_rng(SEED).integers(0, len(x), (DRAWS, len(x)))
    low, high = np.quantile(np.median(x[index], axis=1), [0.025, 0.975], axis=0)
    return estimate, low, high


def rnd(x):
    return "" if x is None else round(float(x), 7)


def exact(rows):
    rows = list(rows)
    cells = defaultdict(list)
    for z in rows:
        cells[z["job"]].append(z)
    for job, r in cells.items():
        portraits = sorted({z["key"] for z in r})
        blocks = sorted({int(z["i"]) for z in r})
        split = r[0]["control"] == "split"
        fields = ["steps", "seed", "control", "trial"]
        if (
            len({tuple(x[k] for k in fields) for x in r}) != 1
            or blocks != list(range(len(blocks)))
            or len(r) != len(portraits) * len(blocks)
            or len({(z["key"], z["i"]) for z in r}) != len(r)
        ):
            raise ValueError("Pairing error")
        metrics = {}
        ratio = []
        order = sorted(r, key=lambda z: (z["key"], int(z["i"])))
        for k in ["rgb", "cue", "latent", "state"]:
            metrics[k] = sum(int(z[k]) for z in r)
        for col in ["ms", "front", "back"]:
            if col != "ms" and not split:
                continue
            for arm in ("a", "b"):
                x = np.array([float(z[arm + "_" + col]) for z in order])
                if not np.isfinite(x).all() or np.min(x) <= 0:
                    raise ValueError("Invalid service time")
                if col == "ms":
                    ratio.append(x.reshape(len(portraits), len(blocks)))
                for label, v in zip(
                    ["p50", "p95", "p99", "max"],
                    np.quantile(x, [0.5, 0.95, 0.99, 1]),
                    strict=True,
                ):
                    metrics[f"{arm}_{col}_{label}"] = rnd(v)
                metrics[f"{arm}_{col}_late"] = int(
                    sum(x > (1280 if col == "ms" else 640))
                )
        for arm in ("a", "b"):
            for col in ("front", "back"):
                for label in ("p50", "p95", "p99", "max", "late"):
                    metrics.setdefault(f"{arm}_{col}_{label}", "")
        m, lower, u = bootstrap(
            np.median(ratio[0], axis=1, keepdims=True)
            / np.median(ratio[1], axis=1, keepdims=True)
        )
        yield dict(
            job=job,
            n=len(r),
            portraits=len(portraits),
            control=r[0]["control"],
            trial=r[0]["trial"],
            steps=int(r[0]["steps"]),
            seed=int(r[0]["seed"]),
            gain=rnd(np.median(ratio[0]) / np.median(ratio[1])),
            paired_gain=rnd(m[0]),
            low=rnd(lower[0]),
            high=rnd(u[0]),
            **metrics,
        )


DIAGNOSTICS = {
    "behavior": (
        "mirror",
        ("0", "1"),
        {
            "blink": "diff",
            "half_lid": "diff",
            "low_lid": "diff",
            "horizontal": "diff",
            "low_gaze_ms": "diff",
            "av_corr": "diff",
            "quiet_move": "diff",
            "quiet_swing_ms": "diff",
            "speech_low_ms": "diff",
            "speech_move": "diff",
            "open_ms": "diff",
            "sustained_ms": "diff",
            "speech_median": "diff",
        },
    ),
    "faces": (
        "mirror",
        ("0", "1"),
        {
            "coverage": "diff",
            "below70_400": "diff",
            "eye10": "diff",
            "eyemed": "diff",
            "iris_drift": "diff",
            "asym95": "diff",
            "lip_contrast": "diff",
            "lip_brightness_step95": "diff",
            "lip_detail": "diff",
            "face_light_iqr": "diff",
            "mouth_jerk95": "diff",
            "mouth_asym95": "diff",
            "yaw_range": "diff",
        },
    ),
    "movement": (
        "clock",
        ("display", "raw"),
        {
            "net8": "ratio",
            "net16": "ratio",
            "net32": "ratio",
            "net64": "ratio",
            "block_err": "diff",
            "half_err": "diff",
            "block_jerk_p95": "diff",
            "half_jerk_p95": "diff",
            "direct8": "ratio",
            "direct64": "ratio",
        },
    ),
}


def contrasts(rows, domain, name, left, right, people):
    axis, views, measures = DIAGNOSTICS[domain]
    index = {}
    for z in rows:
        k = (z["arm"], z["key"], str(z[axis]))
        if k in index:
            raise ValueError("Duplicate measurement")
        index[k] = z
    for v in views:
        a, b = [
            np.array(
                [[float(index[arm, key, v][m]) for m in measures] for key in people]
            )
            for arm in (left, right)
        ]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Missing observation")
        change = b - a
        for j, fn in enumerate(measures.values()):
            if fn == "ratio":
                if np.any(a[:, j] <= 0):
                    raise ValueError("Degenerate control")
                change[:, j] = b[:, j] / a[:, j]
        estimate, lo, hi = bootstrap(change)
        for j, m in enumerate(measures):
            yield {
                "panel": name,
                "domain": domain,
                "view": v,
                "control": left,
                "trial": right,
                "n": len(people),
                "metric": m,
                "effect": measures[m],
                "a": rnd(np.median(a[:, j])),
                "b": rnd(np.median(b[:, j])),
                "paired": rnd(estimate[j]),
                "low": rnd(lo[j]),
                "high": rnd(hi[j]),
                "lower": int((b[:, j] < a[:, j]).sum()),
                "higher": int((b[:, j] > a[:, j]).sum()),
            }


def compare(root, groups, panel, left, right, people=TRANSFER):
    root = Path(root)
    for domain in DIAGNOSTICS:
        rows = []
        for group in groups:
            # The original four trajectories were scored in the first batch.
            path = (
                root / (domain + ".csv")
                if group == "original"
                else root
                / (("face_report" if domain == "faces" else domain) + "_" + group)
                / (domain + ".csv")
            )
            rows.extend(read(path))
        yield from contrasts(rows, domain, panel, left, right, people)
