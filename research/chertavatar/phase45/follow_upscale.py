"""CPU-only resampling control and secondary lag/detail checks on existing RGB."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .behavior import correlation
from .detail import TRANSFER, material, scale
from .face_report import rms
from .follow_size import verify
from .replicate import assay
from .sequence import signal
from .size_repeat import LABEL, PCM


def lag(gap, envelope, shift):
    """Whole-clip envelope lag in ticks, positive if lip movement is later.

    An added audio shift of +2 should reduce the lag estimate by 2 ticks.
    Use equal-length non-wrapped windows for all lags.
    """
    if gap.shape != envelope.shape or len(gap) < 100 or abs(shift) > 2:
        raise ValueError("Bad alignment input")
    cols = np.arange(10, len(gap) - 10)
    corr = [
        correlation(gap[cols], envelope[cols - delay - shift]) for delay in range(-8, 9)
    ]
    if not np.isfinite(corr).all() or np.ptp(corr) < 1e-6:
        return None, None
    return int(np.argmax(corr) - 8), float(max(corr))


def proxy(folder, label, arm):
    sound = signal(24, True)
    if hashlib.sha256(sound.tobytes()).hexdigest() != PCM:
        raise ValueError("Audio changed")
    db = rms(sound[: 768 * 1920])
    envelope = np.clip((db + 53) / 38, 0, 1)
    for who in TRANSFER:
        for mirror in (0, 1):
            path = folder / f"{who}-{label}-{mirror}.csv"
            x = np.genfromtxt(path, names=True, delimiter=",")
            if not np.array_equal(x["t"], np.arange(-1, 768)):
                raise ValueError("Wrong timeline")
            x = x[1:]
            row = {
                "arm": arm,
                "portrait": who,
                "mirror": mirror,
                "valid": int(x["ok"].sum()),
            }
            if row["valid"] >= 0.95 * 768:
                gap = x["gape"]
                best, corr = lag(gap, envelope, 0)
                neg, _ = lag(gap, envelope, -2)
                pos, _ = lag(gap, envelope, 2)
                passed = (
                    best is not None
                    and abs(best) <= 6
                    and neg == best + 2
                    and pos == best - 2
                )
                row.update(
                    lag_ms=40 * best if best is not None else None,
                    peak=corr,
                    earlier=neg,
                    later=pos,
                    calibrated=int(passed),
                    lip_detail=np.nanmedian(x["lip_detail"]),
                    lip_contrast=np.nanmedian(x["lip_contrast"]),
                    reference_corr=correlation(envelope, gap),
                )
            yield row


def project(src, dst):
    n = 0
    with (dst / "blocks.jsonl").open("x") as out:
        for who in TRANSFER:
            for r, y in material(src, who, 512):
                large = scale(y, 640)
                z = scale(large, 512)
                item = {
                    "i": r["i"],
                    "method": "fast",
                    "portrait": who,
                    "sha": hashlib.sha256(z.tobytes()).hexdigest(),
                    "enlarged": hashlib.sha256(large.tobytes()).hexdigest(),
                    "from_rgb": r["sha"],
                }
                out.write(json.dumps(item) + "\n")
                np.save(dst / f"{who}-fast-{r['i']}.npy", z, allow_pickle=False)
                n += 1
    if n != 192:
        raise ValueError("Incomplete resampling")
    (dst / "protocol.json").write_text(
        json.dumps(
            {
                "source": src.name,
                "blocks": 24,
                "pcm": PCM,
                "mixed": True,
                "width": 512,
                "height": 384,
            }
        )
    )
    (dst / "complete.json").write_text(json.dumps({"samples": n}))


def main():
    from inputs import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(1, 5))
    a = p.parse_args()
    raw = Path(os.environ["OLD45"]) / f"rnd{a.index}s"
    src = ROOT.parent / f"narrow{a.index}"
    new = ROOT.parent / f"readnarrow{a.index}"
    if json.loads((new / "complete.json").read_text())["states"] != 192:
        raise ValueError("Missing paired measurements")
    verify(raw, src, a.index)
    with TemporaryDirectory(dir=ROOT) as temp:
        tmp = Path(temp)
        dst = tmp / "trial"
        dst.mkdir()
        project(src, dst)
        with ThreadPoolExecutor(max_workers=2) as workers:
            runs = [
                workers.submit(assay, tmp, LABEL, "fast", face)
                for face in (True, False)
            ]
            for run in runs:
                run.result()
        for name in ("movement", "behavior"):
            if json.loads((tmp / name / "complete.json").read_text())["rows"] != 16:
                raise ValueError("Incomplete reader")
            shutil.copyfile(tmp / name / f"{name}.csv", ROOT / f"{name}.csv")
        shutil.copyfile(dst / "blocks.jsonl", ROOT / "scaled.jsonl")
        entries = []
        for source, label, arm in (
            (raw, "split4", "regular512"),
            (new, LABEL, "short512"),
            (tmp, LABEL, "resampled"),
        ):
            entries.extend(proxy(source / "features", label, arm))
        with (ROOT / "proxy.csv").open("x", newline="") as out:
            w = csv.DictWriter(
                out, fieldnames=list(dict.fromkeys(k for row in entries for k in row))
            )
            w.writeheader()
            w.writerows(entries)
    (ROOT / "complete.json").write_text(
        json.dumps({"index": a.index, "source": src.name, "blocks": 192})
    )


if __name__ == "__main__":
    main()
