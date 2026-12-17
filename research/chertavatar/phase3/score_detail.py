"""Test spatial reconstruction against known targets from earlier 640 runs.

Downsampling existing renders creates aligned 512 inputs. It is deliberately
separate from live 512 generation, which has different noise and motion.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import score
from inputs import ROOT
from PIL import Image

from .detail import calibrate, cubic, difference, fixed, linear, project
from .score_scale import frame, read

PORTRAITS = Path(__file__).resolve().parents[3] / "realtime" / "demo-avatars"


def methods(person):
    other = {"call07": "call02", "call02": "call07"}[person]
    return {
        "fit": calibrate(PORTRAITS / f"{person}.png"),
        "other": calibrate(PORTRAITS / f"{other}.png"),
        "mixed": calibrate(PORTRAITS / f"{person}.png", mixed=True),
    }


def degrade(y):
    return {
        "cubic": np.asarray(
            Image.fromarray(y).resize((512, 384), Image.Resampling.BICUBIC)
        ),
        "linear": np.asarray(
            Image.fromarray(y).resize((512, 384), Image.Resampling.BILINEAR)
        ),
        "area": cv2.resize(y, (512, 384), interpolation=cv2.INTER_AREA),
    }


def enlarged(x, banks):
    for key, kernel in [("cubic", cv2.INTER_CUBIC), ("sinc", cv2.INTER_LANCZOS4)]:
        yield key, cv2.resize(x, (640, 480), interpolation=kernel)
    for key, weights in banks.items():
        yield key, project(x, weights).round().clip(0, 255).astype(np.uint8)


def compare(target, pred, previous):
    r = pred.astype(np.float32) - target
    # Fixed central crop, not a face segmentation or identity score.
    center = r[80:350, 160:480]
    edge = cv2.Laplacian(r, cv2.CV_32F, ksize=1)
    return {
        "psnr_y": float(cv2.PSNR(target, pred)),
        "center_psnr": float(10 * np.log10(255**2 / np.mean(center**2))),
        "mae": float(np.mean(np.abs(r))),
        "lap_error": float(np.abs(edge).mean()),
        "motion_error": float(np.abs(r - previous).mean())
        if previous is not None
        else None,
    }, r


def consecutive(planes, before, bank, retained):
    """Apply a causal difference filter to consecutive model ticks."""
    for mode, x in planes.items():
        mixed = project(x, bank)
        cubic_rgb = project(x, cubic())
        linear_rgb = project(x, linear())
        last = None
        if retained:
            low = before[mode]
            last = project(low, bank), project(low, linear())
        for name, pred in (
            ("cubic", cubic_rgb),
            ("mixed", mixed),
            ("light", difference((mixed, linear_rgb), last, 0.25)),
            ("damped", difference((mixed, linear_rgb), last, 0.5)),
        ):
            yield mode, name, pred.round().clip(0, 255).astype(np.uint8)


def degrade_test(y, confirm):
    planes = degrade(y)
    if confirm:
        # Extra low pass and decimation absent from calibration.
        smoothed = cv2.GaussianBlur(y, (5, 5), 0.65)
        planes["soft"] = cv2.resize(
            smoothed, (512, 384), interpolation=cv2.INTER_LINEAR
        )
    return planes


def main(job, confirm=False, stability=False, temporal=False, followup=False):
    if (temporal and (not confirm or stability)) or (followup and not temporal):
        raise ValueError("Run the temporal study separately on the full-block samples")
    cv2.setNumThreads(1)
    items = read(job, "native" if confirm else "match")
    calibrated = {k: methods(k) for k in ("call07", "call02")}
    if confirm:
        # A different rendering schedule and different positions. Keep
        # the same source clips. This does not estimate generalization.
        for k, other in [("call02", "call07"), ("call07", "call02")]:
            calibrated[k] = {
                "mixed": calibrated[k]["mixed"],
                "alternate": calibrated[other]["mixed"],
            }
    if stability:
        for k in calibrated:
            calibrated[k] = {
                "mixed": calibrated[k]["mixed"],
                "fixed0": fixed(0),
                "fixed1": fixed(1),
                "fixed4": fixed(4),
            }
    maximum = 0
    n = 0
    for (case, offset), row in sorted(items.items()):
        person = case.rsplit("-", 1)[1]
        video = frame(job, row, (480, 640))
        valid = np.flatnonzero((89 + row["offset"] + np.arange(len(video))) % 25 != 24)
        first = 2 if stability else 4 if confirm else 0
        if temporal:
            first = 0 if followup else 6
        for i in range(first, len(valid) - 1, 8):
            prev = {}
            for index in (i, i + 1):
                t = int(valid[index])
                y = cv2.cvtColor(video[t], cv2.COLOR_RGB2GRAY)
                planes = degrade_test(y, confirm)
                if temporal:
                    retained = t > 0 and (t + row["offset"]) % 16 != 0
                    last = (
                        degrade_test(
                            cv2.cvtColor(video[t - 1], cv2.COLOR_RGB2GRAY), confirm
                        )
                        if retained
                        else None
                    )
                    variants = consecutive(
                        planes, last, calibrated[person]["mixed"], retained
                    )
                else:
                    variants = (
                        (mode, method, value)
                        for mode, x in planes.items()
                        for method, value in enlarged(x, calibrated[person])
                    )
                for mode, method, pred in variants:
                    if not n and method == "cubic":
                        base = (
                            project(planes[mode], cubic())
                            .round()
                            .clip(0, 255)
                            .astype(np.uint8)
                        )
                        maximum = int(cv2.absdiff(base, pred).max())
                        if maximum > 1:
                            raise ValueError("Broken 5:4 sampling phase")
                    key = (mode, method)
                    result, prev[key] = compare(y, pred, prev.get(key))
                    score.append(
                        "errors.jsonl",
                        {
                            "key": case,
                            "shift": offset,
                            "method": method,
                            "mode": mode,
                            "tick": t,
                            "slot": index,
                            "ticks": len(valid),
                            **result,
                        },
                    )
                    n += 1
        print(case, offset, n, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "max_mismatch": maximum})
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("job")
    cli.add_argument("--confirm", action="store_true")
    cli.add_argument("--stability", action="store_true")
    cli.add_argument("--temporal", action="store_true")
    cli.add_argument("--followup", action="store_true")
    main(**vars(cli.parse_args()))
