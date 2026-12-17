"""Localize display brightness variation at 640 wide without a new GPU pass."""

import argparse
import json
import os
import sys
from itertools import chain

import numpy as np


def values(rgb):
    from PIL import Image

    return np.asarray(
        [
            np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float32)
            for frame in rgb
        ]
    )


def region(y, keep):
    """Include portrait and background windows in addition to the display mean."""
    parts = {"all": y, "center": y[:, 80:350, 160:480], "wall": y[:, 25:105, 518:618]}
    # Use the same luminance conversion, float32 support and dropped-frame
    # cadence as phase3.display_codec.measures.
    return {key: a.mean((1, 2))[keep] for key, a in parts.items()}


def changes(data, index, cuts, baseline=None):
    y = np.diff(data)
    if len(cuts) != len(y) or index[0] < 0 or len(index) != len(data):
        raise ValueError("Unaligned sequence")
    residual = y if baseline is None else y - np.diff(baseline)
    absolute = np.abs(y)
    return {
        "step": float(np.percentile(absolute, 95)),
        "median": float(np.median(absolute)),
        "peak": float(absolute.max()),
        "jump": float(np.percentile(np.abs(np.diff(y)), 95)),
        "excess": float(np.percentile(np.abs(residual), 95)),
        "seam_count": int(cuts.sum()),
        "seam": float(np.abs(residual[cuts]).mean()) if cuts.any() else 0.0,
        "inside": float(np.abs(residual[~cuts]).mean()),
        "loudest": int(cuts[absolute.argmax()]),
    }


def round_trip(rgb):
    import av

    return np.stack(
        [
            av.VideoFrame.from_ndarray(np.ascontiguousarray(x), format="rgb24")
            .reformat(format="yuv420p")
            .to_ndarray(format="rgb24")
            for x in rgb
        ]
    )


def measure(r, rgb, method):
    from phase2.codec_probe import decoded
    from phase3.score_wire import START, encode

    keep = np.flatnonzero((np.arange(len(rgb)) + START + r["offset"]) % 25 != 24)
    cuts = np.diff(keep // 64) > 0
    bits = encode(rgb, 22)
    d = np.stack(list(decoded(bits)))
    if len(rgb) != len(d):
        raise ValueError("Missing coded pictures")
    prev = None
    for stage, frames in (("rgb", rgb), ("color", round_trip(rgb)), ("avc", d)):
        signals = region(values(frames), keep)
        for panel, y in signals.items():
            stats = changes(y, keep, cuts, None if prev is None else prev[panel])
            yield {
                "key": r["key"],
                "shift": r["shift"],
                "method": method,
                "panel": panel,
                "mode": stage,
                "frames": len(rgb),
                "ticks": len(keep),
                "bytes": len(bits),
                **stats,
            }
        prev = signals


def main():
    argparse.ArgumentParser().parse_args()
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av
    import torch
    from inputs import ROOT

    from phase3.score_output import layer, sessions
    from phase3.score_wire import pairs

    n = 0
    with (ROOT / "sources.jsonl").open("x") as output:
        for row, x, _ in chain(sessions(), pairs(False, "joint")):
            for method in ("cubic", "strength", "bounded"):
                filt = layer(method, row["portrait"])
                raw = np.concatenate(
                    [
                        filt(torch.from_numpy(x[i : i + 16].copy())).numpy()
                        for i in range(0, len(x), 16)
                    ]
                )
                for r in measure(row, raw, method):
                    print(json.dumps(r, allow_nan=False), file=output)
                    n += 1
            output.flush()
            print(row["key"], row["shift"], n, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "codec": av.__version__, "crf": 22})
    )


if __name__ == "__main__":
    main()
