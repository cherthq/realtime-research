"""Is the deficit an isolated jump, or a loss of sustained body movement?"""

import argparse
import csv
import json

import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def observations(t):
    a = t["a"].astype(int)
    b = t["b"].astype(int)
    if np.any(a[1:] != b[:-1]) or not set(b - a) <= {1, 2}:
        raise ValueError("Broken clock")
    v = np.stack([0.5 * (t["l" + d] + t["r" + d]) - t["b" + d] for d in "xy"], axis=1)
    if not np.allclose(norm(v), t["speed"], atol=2.0e-6, equal_nan=True):
        raise ValueError("Inconsistent velocity")
    v[t["support"] < 6] = np.nan
    dt = (b - a).astype(float)
    # Compare central velocity to its neighbors at the real sample times.
    tmid = 0.5 * (a + b)
    acc = np.diff(v, axis=0) / np.diff(tmid)[:, None]
    denom = (tmid[2:] - tmid[:-2])[:, None] / 2
    jerk = np.diff(acc, axis=0) / denom
    q = v[1:-1]
    weight = ((tmid[1:-1] - tmid[:-2]) / (tmid[2:] - tmid[:-2]))[:, None]
    predicted = (1 - weight) * v[:-2] + weight * v[2:]
    error = norm(q - predicted)
    reversal = (q * predicted).sum(axis=-1) < 0
    labels = np.select(
        [a // 32 != b // 32, a // 16 != b // 16, a // 8 != b // 8],
        ["block", "half", "quarter"],
        "rest",
    )
    label = labels[1:-1]
    d = {"n": len(a), "valid": int(np.isfinite(error).sum())}
    for m in ["block", "half", "quarter", "rest"]:
        ok = (label == m) & np.isfinite(error)
        d[m + "_n"] = int(ok.sum())
        if ok.sum() < 8:
            continue
        d[m + "_reject"] = float(reversal[ok].mean())
        for name, y in [
            ("err", error),
            ("speed", norm(q)),
            ("jerk", norm(jerk)),
            ("neighbor", norm(predicted)),
        ]:
            d[m + "_" + name] = float(np.median(y[ok]))
            d[m + "_" + name + "_p95"] = float(np.percentile(y[ok], 95))
    for w in [4, 8, 16, 32, 64]:
        # Compare the distance travelled to the net displacement.
        if len(a) < w:
            continue
        chunks = np.lib.stride_tricks.sliding_window_view(v * dt[:, None], w, axis=0)
        elapsed = np.lib.stride_tricks.sliding_window_view(dt, w).sum(axis=1)
        total = norm(chunks.transpose(0, 2, 1)).sum(axis=1)
        dist = norm(chunks.sum(axis=-1))
        ok = np.isfinite(dist) & (total > 0)
        if ok.sum() >= 16:
            d[f"net{w}"] = float(np.median((dist / elapsed)[ok]))
            d[f"direct{w}"] = float(np.median(dist[ok] / total[ok]))
            d[f"travel{w}"] = float(np.median((total / elapsed)[ok]))
        d[f"n{w}"] = int(ok.sum())
    return d


def main():
    from inputs import ROOT

    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    a = ap.parse_args()
    rows = []
    seen = set()
    for name in a.jobs:
        src = ROOT.parent / name
        if not (src / "complete.json").exists():
            raise ValueError(name)
        for f in sorted(src.glob("call*.csv")):
            if f.stem in seen:
                raise ValueError("Duplicate track")
            seen.add(f.stem)
            key, arm = f.stem.split("-")
            t = np.genfromtxt(
                f, names=True, delimiter=",", dtype=None, encoding="utf-8"
            )
            for clock in ["display", "raw"]:
                rows.append(
                    dict(
                        key=key,
                        arm=arm,
                        clock=clock,
                        **observations(t[t["clock"] == clock]),
                    )
                )
    with (ROOT / "movement.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=sorted(set().union(*(set(r) for r in rows))))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "complete.json").write_text(json.dumps({"rows": len(rows)}))


if __name__ == "__main__":
    main()
