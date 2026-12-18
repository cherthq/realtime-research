"""Calibrate geometric proxies against the person's own frames and sound track.

Count slow eyelid changes separately from quick close/reopen sequences. Silence
tests measure changing lip shape as well as open-mouth area. No landmarks or
audio are official human preference annotations.
"""

import argparse
import csv
import json

import numpy as np

from .face_report import p, rms, runs, spans


def correlation(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 20 or min(a[good].std(), b[good].std()) < 1e-7:
        return np.nan
    return float(np.corrcoef(a[good], b[good])[0, 1])


def score(t, sound):
    if len(t) != len(sound) + 1 or not np.array_equal(
        t["t"][1:], np.arange(len(sound))
    ):
        raise ValueError("Different track lengths")
    r = t[1:]
    n = len(r)
    ok = r["ok"].astype(bool)
    if ok.sum() < n * 0.95:
        raise ValueError("Coverage below 95%")
    # Relative to a high quantile of the warm trajectory (a reference can be
    # blinking). Retain the separate reference-photo metric as a control.
    base = np.nanpercentile(np.stack((r["left"], r["right"])), 90, axis=1)
    lid = 0.5 * (r["left"] / base[0] + r["right"] / base[1])
    s = spans(lid < 0.65)
    short = long = slow = half = 0
    for a, b in s:
        if b - a >= 10:
            long += b - a
            half += int(((lid[a:b] > 0.35) & (lid[a:b] < 0.65)).sum())
        elif (
            a >= 4
            and b <= n - 4
            and 2 <= b - a
            and np.max(lid[a - 4 : a]) > 0.75
            and np.max(lid[b : b + 4]) > 0.75
        ):
            short += 1
        else:
            slow += b - a
    iris = r["iris_y"]
    down = np.where(lid > 0.60, iris, np.nan)
    delta = down - t[0]["iris_y"]
    off = np.abs(r["iris"] - t[0]["iris"])
    blink = lid < 0.55
    # A sustained relative vertical shift on open eyes. The sign is in image axes.
    res = {
        "samples": n,
        "usable": int(ok.sum()),
        "blink": short,
        "partial": slow * 40,
        "low_lid": long * 40,
        "half_lid": half * 40,
        "closed": blink.sum() * 40,
        "vertical": p(delta),
        "hidden_gaze": int(np.isnan(down).sum()),
        "low_gaze_ms": sum(b - a for a, b in spans(delta > 0.055) if b - a >= 10) * 40,
        "horizontal": p(off[lid > 0.60], 90),
        "lid_q25": p(lid, 25),
        "lid_med": p(lid),
    }
    g = r["gape"]
    win = 17
    quiet = (
        np.convolve((sound <= -65.0).astype(int), np.ones(win, dtype=int), mode="same")
        == win
    )
    talk = sound >= -36.0
    # Mouth speed strictly within a state, excluding boundary to the prior state.
    diff = np.abs(np.diff(g))
    x = np.clip((sound + 53.0) / 38.0, 0, 1)
    res["av_corr"] = correlation(x, g)
    for typ, idx in (("quiet", quiet), ("speech", talk)):
        both = idx[1:] & idx[:-1] & np.isfinite(diff)
        d = diff[both]
        res[typ + "_n"] = int(idx.sum())
        res[typ + "_move"] = float(d.mean()) if d.size else None
        res[typ + "_p95"] = p(d, 95)
        res[typ + "_median"] = p(g[idx])
        res[typ + "_range"] = p(g[idx], 90) - p(g[idx], 10) if idx.any() else None
        res[typ + "_jaw"] = p(r["mouth"][idx])
        res[typ + "_texture"] = p(np.abs(np.diff(r["lip_contrast"]))[both], 90)
    res["open_ms"] = int((quiet & (g > 0.08)).sum()) * 40
    res["sustained_ms"] = runs(np.where(quiet, -g, 0), -0.08, 5)
    # 200 ms change in aperture catches articulation during a still open smile.
    q6 = np.convolve(quiet.astype(int), np.ones(6, dtype=int), "valid") == 6
    variation = np.ptp(np.lib.stride_tricks.sliding_window_view(g, 6), axis=-1)
    res["quiet_200ms_q95"] = p(variation[q6], 95)
    res["quiet_swing_ms"] = int((q6 & (variation > 0.055)).sum()) * 40
    res["speech_low_ms"] = int((talk & (g < 0.04)).sum()) * 40
    return res


def main():
    from inputs import ROOT

    from .sequence import series

    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--count-missing", action="store_true")
    a = ap.parse_args()
    rows = []
    seen = set()
    for job in a.jobs:
        src = ROOT.parent / job
        if not (src / "complete.json").exists():
            raise ValueError("Incomplete input")
        sound = None
        for pth in sorted(src.glob("call*.csv")):
            key, arm, mirror = pth.stem.split("-")
            if pth.stem in seen:
                raise ValueError("Duplicate")
            seen.add(pth.stem)
            t = np.genfromtxt(pth, names=True, delimiter=",")
            n = len(t) - 1
            if n % 32:
                raise ValueError("Wrong clock")
            if sound is None:
                sound = rms(series(src, n // 32))
            count = int(t["ok"][1:].sum())
            if a.count_missing and count < 0.95 * n:
                fields = dict(samples=n, usable=count)
            else:
                fields = score(t, sound)
            rows.append(dict(key=key, arm=arm, mirror=mirror, **fields))
    with (ROOT / "behavior.csv").open("x", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
