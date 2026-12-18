"""Check open lips on separate streams, without steering the decoder."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .eye_readout import bounds
from .face_report import rms
from .intervals import read, write
from .sequence import series

PEOPLE = ("call02", "call07")
PANELS = (("lidcalc", "liddev"), ("lidtrain2", "lidtest2"))
SOURCES = (
    ("rawfour01", "fast", "face_raw4", "raw4"),
    ("timedev", "plain", "face_timedev", "tref"),
)


def load(root, which, seq, who):
    folder = root / PANELS[which][seq]
    job, arm, reader, tag = SOURCES[seq]
    d = json.loads((folder / "complete.json").read_text())
    if (d["source"], d["method"], d["blocks"], d["matched"]) != (job, arm, 24, 48):
        raise ValueError("Missing source or matches")
    if not which:
        if "eye_boxes" in d:
            raise ValueError("Unexpected recapture")
        boxes = json.loads((root / "lipsroi" / "regions.json").read_text())
        box = boxes[who]["region"]
        if "lip_boxes" in d and list(box) != list(d["lip_boxes"][who]):
            raise ValueError("Unexpected mouth coordinates")
    else:
        box = d["eye_boxes"][who]
    y, x = bounds(box, 96, 128)
    dims = (32, 128, y.stop - y.start, x.stop - x.start)
    if (
        f"{tag}:{job}:{arm}"
        not in json.loads((root / reader / "complete.json").read_text())["arms"]
    ):
        raise ValueError("Wrong face source")
    series = []
    for f in (folder / "packets.jsonl").read_text().splitlines():
        row = json.loads(f)
        if row["key"] != who:
            continue
        z = np.load(folder / f"{who}-{len(series)}.npy", allow_pickle=False)
        if (
            row["block"] != len(series)
            or z.shape != dims
            or tuple(row["shape"]) != dims
            or hashlib.sha256(z).hexdigest() != row["sha"]
        ):
            raise ValueError("Feature or crop mismatch")
        series.append(z)
    if len(series) != 24:
        raise ValueError("Missing feature block")
    return np.concatenate(series).astype(np.float32)


def target(root, seq, who, mirror):
    _, _, folder, arm = SOURCES[seq]
    t = list(read(root / folder / f"{who}-{arm}-{mirror}.csv"))
    if [int(row["t"]) for row in t] != list(range(-1, 768)):
        raise ValueError("Frame order")
    return np.array([float(row["gape"] or "nan") for row in t[1:]])


def features(x, pooled):
    if not pooled:
        return x.reshape(len(x), -1)
    return np.concatenate(
        [
            xk.mean((-2, -1))
            for row in np.array_split(x, 2, axis=2)
            for patch in np.array_split(row, 3, axis=3)
            for xk in (patch, np.square(patch))
        ],
        axis=1,
    )


def estimate(x, y, dev, second=False):
    used = np.isfinite(y)
    if used.mean() < 0.95 or not np.isfinite(x).all() or not np.isfinite(dev).all():
        raise ValueError("Insufficient calibration")
    target = y[used]
    train = x[used]
    center = train.mean(axis=0)
    train -= center
    gram = (train @ train.T).astype(float)
    query = ((dev - center) @ train.T).astype(float)
    power = np.diag(gram).mean()
    if power <= 0:
        raise ValueError("Degenerate estimate")
    if second:
        gram = np.square(gram / power + 1)
        query = np.square(query / power + 1)
    # Center all inner products against calibration data only.
    bias = gram.mean(axis=0)
    gram -= bias
    query -= bias
    gram -= gram.mean(axis=1, keepdims=True)
    query -= query.mean(axis=1, keepdims=True)
    gram[np.diag_indices_from(gram)] += 0.1 * np.diag(gram).mean()
    return query @ np.linalg.solve(gram, target - target.mean()) + target.mean()


def score(y, x, mask):
    if not mask.any() or not np.isfinite(x).all():
        raise ValueError("Empty selection")
    obs = np.isfinite(y) & mask
    ref = y[obs] > 0.08
    pred = x[obs] > 0.08
    tp = (pred & ref).sum()
    return dict(
        samples=int(mask.sum()),
        valid=int(obs.sum()),
        pos=int(ref.sum()),
        pred=int(pred.sum()),
        tp=int(tp),
        precision=tp / pred.sum() if pred.any() else np.nan,
        recall=tp / ref.sum() if ref.any() else np.nan,
        mae=np.mean(np.abs(x[obs] - y[obs])) if len(ref) else np.nan,
        r=np.corrcoef(x[obs], y[obs])[0, 1]
        if len(ref) > 1 and np.std(x[obs]) > 0 and np.std(y[obs]) > 0
        else np.nan,
    )


def enough(r):
    return bool(
        r["valid"] >= 0.95 * r["samples"]
        and min(r["pos"], r["valid"] - r["pos"]) >= 10
        and r["precision"] >= 0.75
        and r["recall"] >= 0.75
    )


def rank(rows):
    by = {
        (q["variant"], q["key"], q["mirror"], q["source"], q["shift"], q["period"]): q
        for q in rows
    }
    if len(by) != len(rows) or len(rows) != 4 * 2 * 2 * 2 * 2 * 2:
        raise ValueError("Incomplete experiment")
    for v in ("raw", "raw2", "pool", "pool2"):
        merits = []
        for key in PEOPLE:
            for mirror in (0, 1):
                ix = (v, key, mirror)
                full = by[(*ix, "lip", 0, "all")]
                quiet = by[(*ix, "lip", 0, "quiet")]
                margins = [
                    full["r"] - by[(*ix, source, shift, "all")]["r"]
                    for source, shift in [("lip", 137), ("eye", 0)]
                ]
                merits.append(
                    (
                        enough(full)
                        and enough(quiet)
                        and full["r"] >= 0.75
                        and all(x >= 0.1 for x in margins),
                        full["mae"],
                    )
                )
        yield dict(
            variant=v,
            passed=int(all(p[0] for p in merits)),
            worst_mae=max(p[1] for p in merits),
        )


def predictions(root):
    mask = (
        np.convolve(
            (rms(series(root / "face_timedev", 24)) <= -65).astype(int),
            np.ones(17),
            mode="same",
        )
        == 17
    )
    for who in PEOPLE:
        truth = target(root, 0, who, 0)
        for which, name in enumerate(("lip", "eye")):
            x = load(root, which, 0, who)
            y = load(root, which, 1, who)
            for pooled in (False, True):
                for second in (False, True):
                    v = ("pool" if pooled else "raw") + ("2" if second else "")
                    values = estimate(
                        features(x, pooled), truth, features(y, pooled), second
                    )
                    for mirror in (0, 1):
                        actual = target(root, 1, who, mirror)
                        for shift in (0, 137):
                            for period, select in (
                                ("quiet", mask),
                                ("all", np.ones_like(mask)),
                            ):
                                yield dict(
                                    key=who,
                                    source=name,
                                    variant=v,
                                    mirror=mirror,
                                    shift=shift,
                                    period=period,
                                    **score(actual, np.roll(values, shift), select),
                                )
            print(who, name, flush=True)
            del x, y


def main():
    root = Path(os.environ["CHERT_OUTPUT"])
    out = root / os.environ["CHERT_JOB"]
    rows = list(predictions(root))
    summary = list(rank(rows))
    write(out / "gap_probe.csv", rows)
    write(out / "gap_screen.csv", summary)
    passed = [r for r in summary if r["passed"]]
    winner = min(passed, key=lambda r: r["worst_mae"])["variant"] if passed else None
    (out / "complete.json").write_text(
        json.dumps(dict(observations=len(rows), winner=winner))
    )
    print(summary)


if __name__ == "__main__":
    main()
