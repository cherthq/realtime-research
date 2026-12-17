"""Individual trajectories and changes in ocular and oral geometry on fixed RGB.

The ratios are explicit proxies. There is no label for a human blink or a phoneme
inside a rendered trajectory. Report the mirrored estimator separately.
"""

import argparse
import csv
import json

import numpy as np

from .design import TRANSFER


def spans(values):
    x = np.diff(np.r_[0, np.asarray(values, int), 0])
    return list(zip(np.flatnonzero(x == 1), np.flatnonzero(x == -1), strict=True))


def p(x, q=50):
    if not np.isfinite(x).any():
        return None
    return float(np.nanpercentile(x, q))


def runs(x, threshold, minimum):
    return sum(b - a for a, b in spans(x < threshold) if b - a >= minimum) * 40


def features(path, activity):
    t = np.genfromtxt(path, names=True, delimiter=",", dtype=float)
    if t[0]["t"] != -1 or not np.array_equal(t[1:]["t"], np.arange(len(t) - 1)):
        raise ValueError("Non-contiguous samples")
    n = len(t) - 1
    m = t[1:]
    out = dict(coverage=m["ok"].mean(), ticks=n)
    if out["coverage"] < 0.95 or not t[0]["ok"]:
        return out
    left = m["left"] / t[0]["left"]
    right = m["right"] / t[0]["right"]
    lid = 0.5 * (left + right)
    valid = (lid > 0.65) & (np.abs(left - right) < 0.25)
    iris = np.stack([m["iris"], m["iris_y"]], axis=1)
    i0 = np.array([t[0]["iris"], t[0]["iris_y"]])
    short = spans(lid < 0.55)
    out.update(
        eyemed=p(lid),
        eye10=p(lid, 10),
        eye90=p(lid, 90),
        left=p(left),
        right=p(right),
        asym95=p(abs(left - right), 95),
        below60_400=runs(lid, 0.60, 10),
        below70_400=runs(lid, 0.70, 10),
        below80_400=runs(lid, 0.80, 10),
        open_ms=int(np.sum(lid >= 0.80)) * 40,
        blink_like=sum(
            1
            for a, b in short
            if 2 <= b - a <= 9
            and a >= 4
            and b <= n - 4
            and max(lid[a - 4 : a]) > 0.75
            and max(lid[b : b + 4]) > 0.75
        ),
        iris_n=valid.sum(),
        iris_drift=p(np.linalg.norm(iris[valid] - i0, axis=1)),
        yaw_range=p(m["yaw"], 95) - p(m["yaw"], 5),
        face_light_iqr=p(m["eye_light"], 75) - p(m["eye_light"], 25),
        mouth95=p(m["gape"], 95),
        mouth50=p(m["gape"]),
        mouth_jerk95=p(abs(np.diff(m["gape"], n=2)), 95),
        lip_brightness_step95=p(abs(np.diff(m["lip_white"])), 95),
        lip_contrast=p(m["lip_contrast"]),
        lip_detail=p(m["lip_detail"]),
        mouth_asym95=p(abs(m["leftgap"] - m["rightgap"]), 95),
        eye_step95=p(abs(np.diff(lid)), 95),
    )
    if activity is not None:
        if len(activity) != n:
            raise ValueError("Clock mismatch")
        v = activity
        # Exclude the first and final 320 ms of each long digital pause.
        quiet = np.convolve((v == -180.0).astype(int), np.ones(17), mode="same") == 17
        speaking = v >= -36
        g = m["gape"]
        out.update(
            quiet_n=quiet.sum(),
            speech_n=speaking.sum(),
            quiet95=p(g[quiet], 95),
            speech95=p(g[speaking], 95),
            idle_open_ms=int((quiet & (g > 0.08)).sum()) * 40,
            idle_eye70=runs(np.where(quiet, lid, 2.0), 0.70, 10),
            voice_eye70=runs(np.where(speaking, lid, 2.0), 0.70, 10),
        )
    return out


def rms(x):
    y = np.reshape(x, (-1, 1920)).astype(np.float64) / 32768
    z = np.sqrt(np.mean(y * y, axis=1))
    return np.where(z > 0, 20 * np.log10(np.maximum(z, 1e-9)), -180.0)


def main():
    from inputs import ROOT

    from phase3.waveform import waveform

    a = argparse.ArgumentParser()
    a.add_argument("source")
    a.add_argument("--blocks", type=int, default=24)
    opt = a.parse_args()
    root = ROOT.parent / opt.source
    if not (root / "complete.json").exists():
        raise ValueError("Incomplete input")
    data = json.loads((root / "complete.json").read_text())
    activity = (
        rms(waveform(opt.blocks)[: 1920 * 32 * opt.blocks]) if opt.blocks else None
    )
    rows = []
    for path in sorted(root.glob("call*.csv")):
        key, arm, flip = path.stem.split("-")
        values = features(path, activity)
        rows.append(dict(key=key, arm=arm, mirror=int(flip), **values))
    if len(rows) != len(data["arms"]) * len(data["portraits"]) * (
        1 + int(data["mirror"])
    ):
        raise ValueError("Incomplete tracks")
    with (ROOT / "faces.csv").open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=sorted(set().union(*(set(v) for v in rows))))
        out.writeheader()
        out.writerows(rows)
    for arm in sorted({x["arm"] for x in rows}):
        for flip in range(1 + int(data["mirror"])):
            block = [
                x
                for x in rows
                if x["arm"] == arm and x["key"] in TRANSFER and x["mirror"] == flip
            ]
            if not block:
                continue
            print(
                arm,
                flip,
                "n",
                len(block),
                "min coverage",
                min(x["coverage"] for x in block),
                "medians",
                *[
                    round(
                        np.median(
                            [x[col] for x in block if col in x and x[col] != None]
                        ),
                        3,
                    )
                    for col in [
                        "eyemed",
                        "below70_400",
                        "blink_like",
                        "mouth95",
                        "mouth_jerk95",
                        "idle_open_ms",
                    ]
                ],
            )
    (ROOT / "complete.json").write_text(json.dumps(dict(n=len(rows))))


if __name__ == "__main__":
    main()
