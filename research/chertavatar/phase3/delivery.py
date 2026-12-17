"""Does the effect survive H.264 at the application packet boundaries?

Run with the matching PyAV build, CUDA disabled. Decode complete packets
before taking the reference cut and applying the 24 FPS publication mask.
This does not model LiveKit, a native bridge, transcoding, or a display.
"""

import argparse
import hashlib
import json

import av
import numpy as np
from inputs import ROOT
from PIL import Image
from video_codec import encode

from phase2.codec_probe import decoded


def observations(frames, start, length):
    y = np.stack([np.asarray(Image.fromarray(rgb).convert("L")) for rgb in frames])
    if len(y) != length:
        raise ValueError("Codec lost or duplicated frames")
    ticks = np.arange(length)
    keep = ticks[(ticks + start + 89) % 25 != 24]
    diff = np.abs(np.diff(y[keep].astype(np.int16), axis=0))
    spans = np.diff(keep)
    delta = diff.mean((1, 2)) / spans
    face = diff[:, 64:280, 128:384].mean((1, 2)) / spans
    for t in range(3, length - 9):
        if (t + start) % 16:
            continue
        index = int(np.searchsorted(keep, t)) - 1
        hi = int(np.searchsorted(keep, t + 9)) - 1
        yield {
            "t": t,
            "mode": "block" if (start + t) % 32 == 0 else "mid",
            "visible": delta[index],
            "face": face[index],
            "peak": delta[index:hi].max(),
            "absolute": delta[index] * spans[index],
            "span": int(spans[index]),
        }


def main(job):
    source = ROOT.parent / job
    samples = [json.loads(x) for x in (source / "clips.jsonl").read_text().splitlines()]
    if len(samples) != json.loads((source / "complete.json").read_text())["clips"]:
        raise ValueError("Incomplete cohort")
    n = 0
    with (ROOT / "delivery.jsonl").open("x") as dst:
        for i, row in enumerate(samples):
            full = np.load(
                source / (row["full_sha"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            start = row["offset"]
            length = round(row["pause"][1] * 25) + 27
            if (
                full.shape[1:] != (384, 512, 3)
                or len(full) % 32
                or full.dtype != np.uint8
                or hashlib.sha256(full).hexdigest() != row["full_sha"]
                or hashlib.sha256(full[start : start + length]).hexdigest()
                != row["digest"]
            ):
                raise ValueError("Corrupt or mismatched frames")
            labels = {k: row[k] for k in ["key", "shift", "method", "stress"]}
            for kind, size in (("raw", 0), ("single16", 16), ("group32", 32)):
                if row["method"] == "native" and size == 16:
                    continue
                total = 0
                if size:
                    packets = [
                        encode(full[a : a + size], True)
                        for a in range(0, len(full), size)
                    ]
                    total = sum(map(len, packets))
                    frames = [v for packet in packets for v in decoded(packet)]
                    if len(frames) != len(full):
                        raise ValueError("Incomplete video")
                else:
                    frames = full
                for record in observations(
                    frames[start : start + length], start, length
                ):
                    print(
                        json.dumps(
                            dict(**labels, variant=kind, bytes=total, **record),
                            allow_nan=False,
                        ),
                        file=dst,
                    )
                    n += 1
            if (i + 1) % 10 == 0:
                print(i + 1, len(samples), flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"boundaries": n, "av": av.__version__, "job": job})
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    main(p.parse_args().job)
