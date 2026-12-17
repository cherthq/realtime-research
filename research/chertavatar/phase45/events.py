"""Quantify phase locking at packet boundaries relative to in-block controls."""

import argparse
import csv
import json

import numpy as np

from .face_report import spans


def lock(t, period):
    v = np.asarray(t, dtype=float)
    if len(v) < 2:
        return None
    # Unbiased mean cosine similarity of all distinct event phase pairs.
    z = abs(np.exp(2j * np.pi * v / period).sum()) ** 2
    return float((z - len(v)) / (len(v) * (len(v) - 1)))


def features(raw):
    r = raw[1:]
    if not np.array_equal(r["t"], np.arange(len(r))):
        raise ValueError("Sparse clock")
    if not raw[0]["ok"] or r["ok"].mean() < 0.95:
        raise ValueError("Unqualified landmarks")
    lid = 0.5 * (r["left"] / raw[0]["left"] + r["right"] / raw[0]["right"])
    t = np.arange(len(r))
    apex = []
    for a, b in spans(lid < 0.55):
        if (
            2 <= b - a <= 9
            and a >= 4
            and b <= len(t) - 4
            and max(lid[a - 4 : a]) > 0.75
            and max(lid[b : b + 4]) > 0.75
        ):
            apex.append(a + np.argmin(lid[a:b]))
    gap = r["gape"]
    y = np.stack((lid, gap, r["yaw"], r["eye_light"], r["cx"], r["cy"], r["lip_white"]))
    change = abs(np.diff(y, axis=1))
    jump = np.linalg.norm(np.diff(y[4:6], axis=1), axis=0)
    out = {
        "tracked": np.isfinite(lid).sum(),
        "n": len(r),
        "events": len(apex),
        "lock32": lock(apex, 32),
        "lock16": lock(apex, 16),
        "lock8": lock(apex, 8),
        "lock25": lock(apex, 25),
    }
    for k in range(32):
        out[f"p{k}"] = sum(j % 32 == k for j in apex)
    for tag, idx in [
        ("block", t[1:] % 32 == 0),
        ("half", t[1:] % 32 == 16),
        ("other", t[1:] % 8 == 0),
        ("rest", t[1:] % 8 != 0),
    ]:
        if tag == "other":
            idx &= t[1:] % 16 != 0
        if not idx.any():
            continue
        for name, z in zip(
            ["eye", "lip", "yaw", "light", "center", "white"],
            [*change[:4], jump, change[-1]],
            strict=True,
        ):
            out[tag + "_" + name] = float(np.nanmedian(z[idx]))
            out[tag + "_" + name + "_p90"] = float(np.nanpercentile(z[idx], 90))
    return out


def main():
    from inputs import ROOT

    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    args = ap.parse_args()
    seen = set()
    rows = []
    for name in args.jobs:
        src = ROOT.parent / name
        if not (src / "complete.json").exists():
            raise ValueError(name)
        for p in sorted(src.glob("call*.csv")):
            key, arm, mirror = p.stem.split("-")
            if p.stem in seen:
                raise ValueError("Duplicate")
            seen.add(p.stem)
            rows.append(
                dict(
                    key=key,
                    arm=arm,
                    mirror=mirror,
                    **features(np.genfromtxt(p, names=True, delimiter=",")),
                )
            )
    with (ROOT / "events.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
