"""Test what remains after removing broad state changes and boundary jumps.

Two negative controls are important. An always-open jaw in speech can correlate
with amplitude over an entire conversation without articulation within words.
A shoulder jump every 32 ticks can mask a lack of motion in the intervening time.
All corrections are in the scoring code. No displayed pixels are altered.
"""

import argparse
import json

import numpy as np

from .behavior import correlation
from .face_report import rms
from .intervals import write
from .movement import norm


def local(x):
    """Centered 520 ms mean, deliberately undefined near sequence ends."""
    x = np.asarray(x, float)
    return x - np.pad(
        np.convolve(x, np.ones(13) / 13, mode="valid"), 6, constant_values=np.nan
    )


def agreement(db, gape):
    if db.shape != gape.shape or db.ndim != 1 or len(db) < 200:
        raise ValueError("Expect equal continuous tracks")
    x = np.clip((db + 53) / 38, 0, 1)
    g = gape.astype(float)
    spoken = db >= -36
    a, b = local(x), local(g)

    # Permit positives on either side. Positive offset means lips follow audio.
    def lag(d):
        start = max(0, -d)
        end = len(x) - max(0, d)
        return correlation(a[start:end], b[start + d : end + d])

    lags = np.arange(-6, 7)
    corr = np.array([lag(k) for k in lags])
    # Shift the target by >=2s. Preserve all the rendered autocorrelation.
    shifted = [correlation(a, np.roll(b, k)) for k in range(50, len(b) - 49, 25)]
    best = int(np.argmax(corr))
    return {
        "broad": correlation(x, g),
        "spoken": correlation(x[spoken], g[spoken]),
        "detail": corr[6],
        "peak": corr[best],
        "lag_ms": 40 * lags[best],
        "shifted50": np.nanmedian(shifted),
        "shifted95": np.nanpercentile(shifted, 95),
        "strongest": max(shifted),
    }


def velocities(t, n):
    """Reconstruct interval speeds only on known intervals at one clock."""
    a, b = t["a"].astype(int), t["b"].astype(int)
    if (
        not len(a)
        or a[0] != 0
        or b[-1] not in (n - 2, n - 1)
        or (a[1:] != b[:-1]).any()
        or not np.isin(b - a, [1, 2]).all()
    ):
        raise ValueError("Invalid vector clock")
    v = np.stack([0.5 * (t["l" + d] + t["r" + d]) - t["b" + d] for d in "xy"], axis=1)
    if not np.allclose(norm(v), t["speed"], atol=2.0e-6, equal_nan=True):
        raise ValueError("Wrong velocity units")
    v[t["support"] < 6] = np.nan
    # Compute net displacement using actual elapsed ticks, including held frames.
    base = np.repeat(v, b - a, axis=0)
    corrected = v.copy()
    cut = a // 16 != b // 16
    ids = np.flatnonzero(cut & (a > 0) & (b < b[-1]))
    mid = (b + a) / 2
    weight = ((mid[ids] - mid[ids - 1]) / (mid[ids + 1] - mid[ids - 1]))[:, None]
    corrected[ids] = (1 - weight) * v[ids - 1] + weight * v[ids + 1]
    return base, np.repeat(corrected, b - a, axis=0), np.repeat(cut, b - a)


def net(v, length):
    return norm(
        np.lib.stride_tricks.sliding_window_view(v, length, axis=0).mean(axis=-1)
    )


def analyze(face, t, db, view):
    n = len(db)
    if not np.array_equal(face["t"], np.arange(-1, n)):
        raise ValueError("Different sampler clocks")
    tt = np.arange(n)
    if view == "display":
        tt[(tt + 89) % 25 == 24] -= 1
    f = face[1:][tt]
    scores = agreement(db, f["gape"])
    scale = np.nanmedian(f["size"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Missing facial scale")
    h = np.stack([f["cx"], f["cy"]], axis=1)
    basic, smooth, cut = velocities(t[t["clock"] == view], n)
    # Separate changes at packet boundaries from the intervening ones.
    scores["motion_coverage"] = float(np.isfinite(smooth).all(axis=1).mean())
    scores["motion_interior"] = float(np.nanmedian(norm(basic[~cut])))
    scores["motion_edge"] = float(np.nanmedian(norm(basic[cut])))
    for length in (8, 16, 32, 64):
        for name, v in (("base", basic), ("clean", smooth)):
            scores[f"{name}{length}"] = float(np.nanmedian(net(v, length)))
        scores[f"head{length}"] = float(
            np.nanmedian(norm(h[length:] - h[:-length])) / length
        )
    w = 8
    nonseam = ~np.lib.stride_tricks.sliding_window_view(cut, w).any(axis=1)
    mid = net(basic, w)
    scores["interior8"] = float(np.nanmedian(mid[nonseam]))
    first = np.arange(len(mid)) % 32 < 16
    for label, half in (("front", first), ("back", ~first)):
        valid = mid[nonseam & half]
        scores[label + "8"] = float(np.nanmedian(valid)) if len(valid) else None
    scores["interior_n"] = int(np.isfinite(mid[nonseam]).sum())
    # At this window length the voice cue and the motion use the same end times.
    volume = np.lib.stride_tricks.sliding_window_view(db, w + 1).max(axis=1)
    # Strictly quiet windows and clear speech, excluding mixed windows.
    levels = np.lib.stride_tricks.sliding_window_view(db, w + 1)
    for kind, mask in [
        ("quiet", volume < -65),
        ("spoken", (levels >= -36).sum(1) >= 6),
    ]:
        val = net(smooth, w)
        vals = val[mask[: len(val)]]
        scores[kind + "_body8"] = float(np.nanmedian(vals)) if len(vals) else None
        scores[kind + "_n"] = int(np.isfinite(vals).sum())
    # Normalized motion is reported only to compare framing across portraits.
    scores["size"] = float(scale)
    return scores


def evaluate(faces, vectors):
    from .sequence import series

    if not all((p / "complete.json").exists() for p in (faces, vectors)):
        raise ValueError("Incomplete sources")
    wave = None
    for record in sorted(vectors.glob("call*.csv")):
        key, arm = record.stem.split("-")
        t = np.genfromtxt(
            record, names=True, delimiter=",", dtype=None, encoding="utf-8"
        )
        for flip in (0, 1):
            f = np.genfromtxt(
                faces / f"{record.stem}-{flip}.csv", names=True, delimiter=","
            )
            if wave is None:
                wave = rms(series(faces, (len(f) - 1) // 32))
            for view in ("raw", "display"):
                if flip and view == "display":
                    continue
                yield dict(
                    key=key,
                    arm=arm,
                    view=view,
                    mirror=flip,
                    **analyze(f, t, wave, view),
                )


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", help="face_job/motion_job")
    args = p.parse_args()
    rows = []
    for pair in args.sources:
        left, right = pair.split("/")
        rows.extend(evaluate(ROOT.parent / left, ROOT.parent / right))
    if len({(r["key"], r["arm"], r["view"], r["mirror"]) for r in rows}) != len(rows):
        raise ValueError("Overlapping trajectories")
    write(ROOT / "rhythm.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
