"""Round-trip the 640 output in the offline x264 preset, outside the worker.

All packet boundaries follow the original 16-tick clock. The playground
still expects 512 pixels and is not a deployment target for this test.
"""

import hashlib
import json
import sys
import time

import av
import numpy as np
from inputs import ROOT
from PIL import Image
from video_codec import encode

from phase2.codec_probe import decoded


def measures(values):
    y = np.stack([np.asarray(Image.fromarray(x).convert("L")) for x in values]).astype(
        np.float32
    )
    crop = y[:, 80:350, 160:480]
    wall = y[:, 25:105, 518:618]
    lap = (
        crop[:, 1:-1, 2:]
        + crop[:, 1:-1, :-2]
        + crop[:, 2:, 1:-1]
        + crop[:, :-2, 1:-1]
        - 4 * crop[:, 1:-1, 1:-1]
    )
    return {
        "detail": float(np.median(np.abs(lap).mean((1, 2)))),
        "step": float(np.percentile(np.abs(np.diff(y.mean((1, 2)))), 95)),
        "wall": float(np.median(np.abs(np.diff(wall, axis=0)).mean((1, 2)))),
        "clipped": float(np.mean((y == 255) | (y == 0))),
        "motion": float(np.median(np.abs(np.diff(crop, axis=0)).mean((1, 2)))),
    }


def main(job):
    folder = ROOT.parent / job
    samples = [json.loads(x) for x in (folder / "clips.jsonl").read_text().splitlines()]
    if len(samples) != json.loads((folder / "complete.json").read_text())["clips"]:
        raise ValueError("Partial output")
    outputs = 0
    with (ROOT / "stats.jsonl").open("x") as dst:
        for r in samples:
            name = r["method"]
            if name not in ("cubic5", "mixed5", "tempo5", "strength5", "balance"):
                continue
            a = np.load(
                folder / (r["full_sha"] + ".npy"), allow_pickle=False, mmap_mode="r"
            )
            size = (384, 512) if name == "balance" else (480, 640)
            start = r["offset"]
            length = round(r["pause"][1] * 25) + 27
            if (
                a.dtype != np.uint8
                or a.shape[1:] != (*size, 3)
                or len(a) % 16
                or hashlib.sha256(a).hexdigest() != r["full_sha"]
                or hashlib.sha256(a[start : start + length]).hexdigest() != r["digest"]
            ):
                raise ValueError("Invalid input to display codec")
            decoded_frames = []
            sizes = []
            times = []
            for t in range(0, len(a), 16):
                before = time.perf_counter()
                part = encode(a[t : t + 16], True)
                times.append(1000 * (time.perf_counter() - before))
                sizes.append(len(part))
                decoded_frames.extend(decoded(part))
            if len(decoded_frames) != len(a) or any(
                x.shape != a[0].shape for x in decoded_frames
            ):
                raise ValueError("Codec changed length or geometry")
            keys = {k: r[k] for k in ("method", "key", "shift")}
            keep = [j for j in range(start, start + length) if (j + 89) % 25 != 24]
            for label, b in [("source", a), ("codec", decoded_frames)]:
                frames = [b[j] for j in keep]
                if name == "balance":
                    frames = [
                        np.asarray(
                            Image.fromarray(x).resize(
                                (640, 480), Image.Resampling.BICUBIC
                            )
                        )
                        for x in frames
                    ]
                print(
                    json.dumps(
                        {
                            **keys,
                            **measures(frames),
                            "mode": label,
                            "n": len(frames),
                            "packets": len(sizes),
                            "bytes": sum(sizes) if label == "codec" else 0,
                            "encode_ms": float(np.median(times))
                            if label == "codec"
                            else 0,
                        },
                        allow_nan=False,
                    ),
                    file=dst,
                )
                outputs += 1
            print(r["key"], r["shift"], name, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": outputs, "av": av.__version__})
    )


if __name__ == "__main__":
    main(sys.argv[1])
