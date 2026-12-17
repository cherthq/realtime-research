"""Check fixed pixel phase before inferring an artificial degradation on real renders."""

import argparse
import json
import os
import sys

import numpy as np

from .lattice import choose, phase_score
from .receiver import references

PERIODS = (2, 4, 8, 16, 32)


def pattern(y):
    """Mean residual and the first Fourier component of the gradient at each scale.

    Use the same valid strip for each phase. A symmetric second difference
    cancels ramps. The gradient measures phase-locked contrast even when
    the signed additive component is zero.
    """
    if y.ndim != 2 or min(y.shape) < 96 or any(n % 32 for n in y.shape):
        raise ValueError("Need a 32-pixel lattice with a full margin")
    gray = y.astype(np.float32)
    residual = gray - 0.25 * (
        np.roll(gray, 1, 0)
        + np.roll(gray, -1, 0)
        + np.roll(gray, 1, 1)
        + np.roll(gray, -1, 1)
    )
    interior = residual[32:-32, 32:-32]
    phase = interior.reshape(interior.shape[0] // 32, 32, -1, 32).mean(
        (0, 2), dtype=np.float64
    )
    axes = []
    for signal in (gray, gray.T):
        step = np.abs(np.diff(signal, axis=1))
        gradient = step[32:-32, 32:-31].reshape(-1, 32).mean(0, dtype=np.float64)
        axes.append(gradient / max(1e-9, gradient.mean()) - 1)
    return phase, np.stack(axes)


def energy(grid, axes):
    if grid.shape != (32, 32) or axes.shape != (2, 32):
        raise ValueError("Unexpected tile")
    v = {}
    for n in PERIODS:
        grouped = grid.reshape(32 // n, n, -1, n).mean((0, 2))
        v["tile" + str(n)] = float(np.sqrt(np.mean(grouped**2)))
        amplitude = np.abs(np.fft.rfft(axes, axis=1)[:, 32 // n]) / 32
        for name, a in zip(("x", "y"), amplitude, strict=True):
            v[name + str(n)] = float(a)
    return v


def summarize(images):
    from PIL import Image

    samples = []
    for img in images:
        y = np.asarray(Image.fromarray(img).convert("L"))
        samples.append((*pattern(y), phase_score(y)))
    grid, axes, res = map(np.stack, zip(*samples, strict=True))
    g = grid.mean(0)
    # The first and second halves share absolute pixel coordinates.
    # Their cross product avoids falsely reading random texture as a bias.
    a, b = np.array_split(grid, 2)
    locked = (a.mean(0) * b.mean(0)).mean()
    return {
        "first": float(res[0]),
        "mean": float(np.mean(res)),
        "q05": float(np.quantile(res, 0.05)),
        "q95": float(np.quantile(res, 0.95)),
        "floor": float(locked),
        "zero": float(np.sqrt(np.mean(grid**2))),
        **energy(g, axes.mean(0)),
    }


def streams(row, src):
    from phase3.score_wire import encode

    from .keyframe import verify

    yield "raw", src
    for crf in (20, 30):
        low, ok = verify(encode(src, crf), len(src), "base")
        if not ok:
            raise ValueError("Invalid reset")
        yield f"avc{crf}", low


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av
    from inputs import ROOT

    from phase3.score_output import sessions
    from phase3.score_wire import pairs

    ticks = 0
    with (ROOT / "signature.jsonl").open("x") as fp:
        for seq in (sessions(), pairs(False, "joint")):
            for row, source, _ in seq:
                for k, x in streams(row, source):
                    crf = 30 if k == "avc30" else 20
                    neutral = np.mean(
                        [phase_score(lo) for lo, _ in references(row["portrait"], crf)]
                    )
                    offset = phase_score(
                        references(row["portrait"], crf, box=True)[0][0]
                    )
                    result = summarize(x)
                    record = {
                        "key": row["key"],
                        "shift": row["shift"],
                        "method": k,
                        "n": len(x),
                        "nominal": float(neutral),
                        "box": offset,
                        "select": choose((neutral, offset), result["first"]),
                        **result,
                    }
                    print(json.dumps(record, allow_nan=False), file=fp, flush=True)
                    ticks += 1
                print(ticks, row["key"], flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": ticks, "codec": av.__version__})
    )


if __name__ == "__main__":
    main()
