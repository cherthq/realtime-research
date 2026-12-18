"""Could an arbitrary silent interval also pass the speech opening test?"""

import argparse
import json
from multiprocessing import get_context

import numpy as np

from .external import FS, pcm
from .external_read import envelope, read, samples
from .intervals import rnd, write


def shifts(item):
    # Shift by multiples of four seconds. This keeps both 4- and 25-tick phases.
    n = item["frames"]
    blocked = np.zeros(n, bool)
    spans = []
    for start, stop in item["spans"]:
        a, b = start // FS, (stop + FS - 1) // FS
        x, y = max(a - 20, 0), min(b + 20, n)
        blocked[x:y] = True
        spans.append((a, b, x, y))
    fits = []
    prefix = np.r_[0, blocked.cumsum()]
    for i, (_, _, x, y) in enumerate(spans):
        options = [
            d
            for d in range(-(x // 100) * 100, n - y + 1, 100)
            if d and prefix[x + d] == prefix[y + d]
        ]
        fits.append((len(options), i, sorted(options, key=lambda d: (abs(d), d))))
    selected = [None] * len(spans)
    for _, i, options in sorted(fits):
        _, _, x, y = spans[i]
        for d in options:
            if not blocked[x + d : y + d].any():
                selected[i] = d
                blocked[x + d : y + d] = True
                break
    return list(zip(spans, selected, strict=True))


def compare(item, t, gape, active):
    key = item["key"]
    for i, ((a, b, x, y), d) in enumerate(shifts(item)):
        event = dict(
            key=key,
            clip=i,
            d=d,
            active=0,
            surrounding=0,
            usable=0,
            real=None,
            silent=None,
            real_contrast=None,
            silent_contrast=None,
        )
        if d is not None:
            if active[x + d : y + d].any():
                raise ValueError("Speech in silent control")
            core = t[(t >= a) & (t < b) & active[t]]
            around = t[(t >= x) & (t < y) & ~active[t] & ((t < a) | (t >= b))]

            def pair(idx):
                return idx[np.isfinite(gape[idx]) & np.isfinite(gape[idx + d])]

            peaks, local = pair(core), pair(around)
            event.update(active=len(peaks), surrounding=len(local))
            if len(peaks) >= max(5, 0.8 * len(core)) and len(local) >= max(
                5, 0.8 * len(around)
            ):
                event["usable"] = 1
                for label, k in [("real", 0), ("silent", d)]:
                    contrast = np.percentile(gape[peaks + k], 90) - np.percentile(
                        gape[local + k], 90
                    )
                    event[label] = int(contrast > 0.02)
                    event[label + "_contrast"] = rnd(contrast)
        yield event


def collect(spec):
    import cv2
    import mediapipe as mp
    from .landmarks import sample

    cv2.setNumThreads(1)
    src, asset, item, blocks = spec
    present = []
    active, _ = envelope(pcm(asset, item))
    curves = np.full((2, item["frames"]), np.nan)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as mesh:
        for t, frame in samples(src, item, blocks, True):
            if t % 4:
                continue
            present.append(t)
            for m in (0, 1):
                try:
                    row = sample(mesh, frame, bool(m))
                except cv2.error:
                    continue
                if row["ok"]:
                    curves[m, t] = row["gape"]
    t = np.asarray(present)
    if not np.array_equal(
        t, [j for j in range(0, item["frames"], 4) if (89 + j) % 25 != 24]
    ):
        raise ValueError("Incomplete display calendar")
    return [
        dict(job=src.name, mirror=m, **v)
        for m in (0, 1)
        for v in compare(item, t, curves[m], active)
    ]


def audit(root, by_method):
    """Validate the release calendar and summarize paired hits for each reading."""
    import pandas as pd

    from .external import panel
    from .intervals import bootstrap
    from .framing import WIDE

    events, rows = [], []
    for method, name in by_method.items():
        d = root / ("quiet" + name)
        p = json.loads((root / name / "protocol.json").read_text())
        cases = panel(root / p["source"])
        expected = [
            (z["key"], i, m, d or 0)
            for z in cases
            for m in (0, 1)
            for i, (_, d) in enumerate(shifts(z))
        ]
        test = pd.read_csv(d / "events.csv", dtype={"key": str})
        if (
            p["method"] != method
            or json.loads((d / "complete.json").read_text()) != dict(job=name, rows=160)
            or set(test.job) != {name}
            or len(test) != 160
            or test.d.count() != 144
            or list(
                test[["key", "clip", "mirror", "d"]]
                .fillna(0)
                .itertuples(index=False, name=None)
            )
            != expected
            or not np.array_equal(test.real.notna(), test.usable.eq(1))
            or not np.array_equal(test.silent.notna(), test.usable.eq(1))
            or (
                test.usable.eq(1)
                & ((test.active < 5) | (test.surrounding < 5) | test.d.isna())
            ).any()
        ):
            raise ValueError("Missing or unmatched controls")
        test["method"] = method
        test["full_body"] = test.key.isin(WIDE).astype(int)
        events.append(test)
        for mirror, frame in test.groupby("mirror"):
            use = frame[frame.usable == 1]
            v = use.groupby("key")[["real", "silent"]].mean()
            center, lo, hi = bootstrap((v.real - v.silent).to_numpy()[:, None])
            rows.append(
                dict(
                    method=method,
                    mirror=mirror,
                    cases=len(v),
                    assigned=frame.d.count(),
                    tracked=len(use),
                    real=int(use.real.sum()),
                    silent=int(use.silent.sum()),
                    median=rnd(center[0]),
                    lower=rnd(lo[0]),
                    upper=rnd(hi[0]),
                )
            )
    return pd.concat(events), pd.DataFrame(rows)


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("job")
    a = p.parse_args()
    src = ROOT.parent / a.job
    jobs = [(src, *d) for d in read(src)]
    with get_context("spawn").Pool(4) as pool:
        rows = sum(pool.map(collect, jobs), [])
    if len(rows) != 160:
        raise ValueError("Expected all 80 matched decisions in both directions")
    write(ROOT / "events.csv", rows)
    (ROOT / "complete.json").write_text(json.dumps(dict(job=a.job, rows=len(rows))))


if __name__ == "__main__":
    main()
