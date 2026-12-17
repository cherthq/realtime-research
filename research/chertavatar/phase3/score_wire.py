"""Does the higher spatial grid help after matching an H.264 byte budget?

This experiment resets the offline encoder on the first tick of each short
clip. It does not measure a call or set a network rate. The calibration uses
the first recording and never reads quality scores to choose an encoder.
"""

import argparse
import json
import os
import sys

import numpy as np
from inputs import ROOT

from . import score_iqa

CANDIDATES = tuple(range(20, 31))
START = 89


def records(job, calibration, method="balance"):
    path = ROOT.parent / job
    meta = json.loads((path / "complete.json").read_text())
    rows = (path / "clips.jsonl").read_text().splitlines()
    if len(rows) != meta["clips"] or meta["thermal_us"] != {"SW": 0, "HW": 0}:
        raise ValueError("Invalid matched screen")
    result = {}
    for line in rows:
        item = json.loads(line)
        if item["method"] != method or item["stress"] != (not calibration):
            continue
        key = item["key"], item["shift"]
        if key in result or item["key"].startswith("case-1-") != calibration:
            raise ValueError("Crossed calibration boundary")
        result[key] = item
    if len(result) != (8 if calibration else 24):
        raise ValueError("Missing portrait or offset")
    return result


def pairs(calibration, method="balance"):
    if method not in {"balance", "joint"}:
        raise ValueError("Unknown rate comparison")
    low, high = (
        ("final", "wide5")
        if calibration and method == "balance"
        else ("stack", "wide6")
    )
    a, b = records(low, calibration, method), records(high, calibration, method)
    if set(a) != set(b):
        raise ValueError("Missing paired clip")
    for key in sorted(a):
        r, s = a[key], b[key]
        if any(
            r[k] != s[k]
            for k in ("seed", "shift", "offset", "pause", "portrait", "noise_sha")
        ):
            raise ValueError("Different source or initial RNG")
        x = score_iqa.verify(ROOT.parent / low / (r["digest"] + ".npy"), r["digest"])
        y = score_iqa.verify(ROOT.parent / high / (s["digest"] + ".npy"), s["digest"])
        if x.shape[2] != 512 or y.shape[2] != 640 or len(x) != len(y):
            raise ValueError("Unexpected resolution or duration")
        yield r, x, y


def encode(frames, crf):
    from video_codec import _h264, _packet, dimensions

    # Four packets per GOP in the normal path. A final partial GOP is
    # decoded too. No extra frame padding enters either byte count.
    out = []
    for i in range(0, len(frames), 64):
        encoder = _h264(size=dimensions(frames))
        encoder.options = {**encoder.options, "crf": str(crf)}
        out.append(_packet(encoder, frames[i : i + 64]))
    return b"".join(out)


def calibrate():
    stats = []
    for r, x, y in pairs(True):
        baseline = len(encode(x, 20))
        for crf in CANDIDATES:
            stats.append(
                {
                    "key": r["key"],
                    "shift": r["shift"],
                    "base": baseline,
                    "crf": crf,
                    "large": len(encode(y, crf)),
                }
            )
    scales = {}
    for crf in CANDIDATES:
        at = [m for m in stats if m["crf"] == crf]
        scales[crf] = sum(d["large"] for d in at) / sum(d["base"] for d in at)
    choice = min(CANDIDATES, key=lambda k: abs(np.log(scales[k])))
    print("calibration", choice, scales[choice], flush=True)
    (ROOT / "protocol.json").write_text(
        json.dumps({"choice": choice, "rows": stats}, allow_nan=False)
    )
    return choice


def fidelity(raw, received, offset):
    if received.shape != raw.shape:
        raise ValueError("Dropped or resized pictures")
    keep = np.flatnonzero((START + offset + np.arange(len(raw))) % 25 != 24)

    # BT.601 luma, 0-255. Measure motion introduced by the codec alone.
    def gray(x):
        a = x[keep].astype(np.float32)
        return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114

    residual = gray(received) - gray(raw)
    mse = np.mean(residual**2, dtype=np.float64)
    temporal = abs(np.diff(residual, axis=0)).mean(axis=(1, 2)) / np.diff(keep)
    return float(10 * np.log10(255**2 / max(1e-10, mse))), float(temporal.mean())


def main(test):
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av

    if not test:
        crf = calibrate()
        (ROOT / "complete.json").write_text(
            json.dumps(
                {"crf": crf, "rows": len(CANDIDATES) * 8, "codec": av.__version__}
            )
        )
        return

    from phase2.codec_probe import decoded

    source = json.loads((ROOT.parent / "rate" / "complete.json").read_text())
    crf = source["crf"]
    if source["codec"] != av.__version__ or crf not in CANDIDATES or crf == 20:
        raise ValueError("Missing valid paired calibration")
    model = score_iqa.evaluator()
    count = 0
    with (ROOT / "scores.jsonl").open("x") as out:
        for r, x, y in pairs(False):
            keep = score_iqa.samples(len(x), START + r["offset"])
            for method, data, quality in [
                ("base", x, 20),
                ("large", y, 20),
                ("budget", y, crf),
            ]:
                bits = encode(data, quality)
                rgb = np.stack(list(decoded(bits)))
                psnr, temporal = fidelity(data, rgb, r["offset"])
                for vote in score_iqa.quality(rgb[keep], model):
                    row = dict(
                        key=r["key"],
                        shift=r["shift"],
                        method=method,
                        crf=quality,
                        size=len(bits),
                        frames=len(data),
                        psnr=psnr,
                        residual=temporal,
                        **vote,
                    )
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    count += 1
            print(r["key"], r["shift"], count, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": count,
                "crf": crf,
                "codec": av.__version__,
                "weights": score_iqa.SHA,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    main(p.parse_args().test)
