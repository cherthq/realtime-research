"""Compare the last word, pause and restart to the aligned motion reference.

Source labels remain fixed under mouth-threshold and mirrored sensitivity tests.
Record invalid windows and a separate timing count. Do not impute unseen lips.
"""

import argparse
import csv
import json

import numpy as np

from .face_report import spans
from .sequence import SOURCES


def distance(x, y):
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return None
    return float(np.mean(np.abs(x[finite] - y[finite])))


def reopening(x, t, *, threshold):
    # Require both a closed sample and an adjacent two-tick opening.
    if t - 10 < 0 or t + 12 > len(x):
        raise ValueError("Insufficient temporal support")
    s = x[t - 10 : t + 12]
    if not np.isfinite(s).all():
        return None
    for i in range(1, len(s) - 1):
        if s[i - 1] <= threshold and min(s[i], s[i + 1]) > threshold:
            return i - 10
    return None


def edge(truth, predicted, start, end, cut, offset, threshold):
    if not (len(truth) == len(predicted) == 100 and 10 <= start < cut <= end <= 88):
        raise ValueError("Incorrect source alignment")
    # Use the model clock for temporal association. Use the actual display
    # sampling rule and corresponding hold times for interval statistics.
    shown = np.flatnonzero((89 + offset + np.arange(len(truth))) % 25 != 24)

    def section(left, right):
        t = shown[(shown >= left) & (shown < right)]
        mask = np.isfinite(predicted[t]) & np.isfinite(truth[t])
        return t, mask

    # Durations include a held tick at the start of the scored span.
    # Sample counts below count only new pictures, never duplicate a hold.
    q = np.arange(start + 3, cut)
    q[(89 + offset + q) % 25 == 24] -= 1
    ok = np.isfinite(predicted[q]) & np.isfinite(truth[q])
    d = np.full(len(q), 40, dtype=int)
    orig = truth[q] <= 0.08
    over = ok & orig & (predicted[q] > threshold)
    lengths = [int(d[a:b].sum()) for a, b in spans(over)]
    x = {
        "quiet_usable_ms": int(d[ok & orig].sum()),
        "quiet_open_ms": int(d[over].sum()),
        "sustained_ms": sum(z for z in lengths if z >= 200),
        "unknown_ms": int(d[~ok].sum()),
        "at_risk": int((~np.isfinite(predicted[shown])).sum()),
        "max_open_ms": max(lengths, default=0),
    }
    for name, left, right in (
        ("last", start - 10, start),
        ("first", end, end + 10),
        ("active", 0, 100),
    ):
        t, vis = section(left, right)
        valid = t[vis & (truth[t] > 0.08)]
        x[name + "_n"] = len(valid)
        x[name + "_miss"] = int((predicted[valid] <= threshold).sum())
        x[name + "_error"] = distance(predicted[t], truth[t])
    original = reopening(truth, end, threshold=0.08)
    observed = reopening(predicted, end, threshold=threshold)
    x["src_tick"] = original
    x["pred_tick"] = observed
    x["restart_ms"] = (
        None if original is None or observed is None else 40 * (observed - original)
    )
    lag = alignment(truth, predicted)
    x.update(lag)
    return x


def alignment(truth, predicted):
    from .behavior import correlation

    # Hold the set of source positions fixed across lag candidates.
    values = [correlation(truth[6:94], predicted[6 + i : 94 + i]) for i in range(-6, 7)]
    if not np.isfinite(values).all():
        return {"corr": None, "best_ms": None, "peak": None, "margin": None}
    offset = int(np.argmax(values))
    return {
        "corr": values[6],
        "best_ms": 40 * (offset - 6),
        "peak": max(values),
        "margin": max(values) - values[6],
    }


def main():
    import cv2
    import mediapipe as mp
    from inputs import ROOT, cases
    from phase1_score import reference

    from phase3.media_clock import positions

    from .sequence import series, signal

    args = argparse.ArgumentParser()
    args.add_argument("jobs", nargs="+")
    opts = args.parse_args()
    cv2.setNumThreads(1)
    records = cases()[::2]
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        reference_track = [positions(r["key"], reference(r, mesh)) for r in records]
    count = 0
    seen = set()
    with (ROOT / "edges.csv").open("x", newline="") as fp:
        writer = None
        for item in opts.jobs:
            source = ROOT.parent / item
            pcm = signal(24, True)[: 768 * 1920]
            if not np.array_equal(series(source, 24), pcm):
                raise ValueError("This test needs the four-source fixture")
            for path in sorted(source.glob("call*.csv")):
                k, arm, flip = path.stem.split("-")
                if path.stem in seen:
                    raise ValueError("Duplicate track")
                seen.add(path.stem)
                trace = np.genfromtxt(path, names=True, delimiter=",")
                if not np.array_equal(trace["t"], np.arange(-1, 768)):
                    raise ValueError("Noncontiguous evaluated track")
                offset = 0
                for i, (r, truth, gap) in enumerate(
                    zip(records, reference_track, SOURCES, strict=True)
                ):
                    offset += gap
                    output = trace["gape"][1 + offset : 1 + offset + 100]
                    start, end = (round(25 * z) for z in r["pause"])
                    for threshold in (0.065, 0.08, 0.095):
                        row = dict(
                            key=k,
                            arm=arm,
                            mirror=flip,
                            recording=i + 1,
                            offset=offset,
                            threshold=threshold,
                            **edge(
                                truth, output, start, end, r["cut"], offset, threshold
                            ),
                        )
                        if writer is None:
                            writer = csv.DictWriter(fp, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        count += 1
                    offset += 160
    if not count:
        raise ValueError("No scored tracks")
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": count, "tracks": len(seen)})
    )
    print("scored", count, "rows")


if __name__ == "__main__":
    main()
