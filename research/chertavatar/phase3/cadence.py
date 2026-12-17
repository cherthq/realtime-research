"""Bounded H.264 prediction across contiguous, already selected windows.

The receiver has to support dependent pictures and ordered delivery.
A speculative encoder is linear. Consuming a prefix twice gives a fresh
keyframe on the retry, never a reference to abandoned video.
"""

import hashlib
import json
import random
import time
from dataclasses import dataclass

import numpy as np

SPANS = (1, 2, 4, 8)


@dataclass
class Chain:
    end: int
    used: int
    span: int
    size: tuple[int, int]
    encoder: object | None
    shown: int | None = None


def packet(frames, tick, previous, *, span, quiet_trim=0):
    from video_codec import _h264, _packet, dimensions

    if (
        span not in SPANS
        or quiet_trim not in (0, 2)
        or len(frames) != 16 - quiet_trim
        or tick < 0
    ):
        raise ValueError("Require a fixed H.264 group of 16-frame packets")
    size = dimensions(frames)
    used = 0
    pts = 0
    codec = None
    if previous is not None:
        if previous.end != tick or previous.span != span or previous.size != size:
            raise ValueError("Cannot continue a different video group")
        codec, previous.encoder = previous.encoder, None
        if codec is not None:
            used = previous.used
            pts = previous.shown if previous.shown is not None else used * 16
    if codec is None:
        codec = _h264(size=size)
    part = _packet(codec, frames, pts)
    used += 1
    state = (
        None
        if used == span
        else Chain(tick + 16, used, span, size, codec, pts + len(frames))
    )
    return part, state


def play(item, previous, h264, mode, *, span):
    from functools import partial

    from video_codec import encode_live

    return encode_live(item, previous, h264, mode, sequence=partial(packet, span=span))


def plane(frame):
    from PIL import Image

    return np.asarray(Image.fromarray(frame).convert("L"), dtype=np.int16)


def score(frames, span):
    from phase2.codec_probe import decoded

    packets = []
    lengths = []
    elapsed = []
    video = []
    previous = None
    for t in range(0, len(frames), 16):
        start = time.perf_counter()
        data, previous = packet(frames[t : t + 16], t, previous, span=span)
        elapsed.append((time.perf_counter() - start) * 1000.0)
        lengths.append(len(data))
        packets.append(data)
        # Restart the decoder for each group. Nothing crosses the reset.
        if previous is None or t + 16 == len(frames):
            before = len(video)
            video.extend(map(plane, decoded(b"".join(packets))))
            if len(video) - before != len(packets) * 16:
                raise ValueError("Group length mismatch")
            packets.clear()
    return np.stack(video), lengths, elapsed


def metrics(original, output):
    if original.shape != output.shape:
        raise ValueError("Mismatched decoded presentation")
    keep = np.flatnonzero((np.arange(len(original)) + 89) % 25 != 24)
    d = output[keep] - original[keep]
    error = np.abs(np.diff(d, axis=0)).mean((1, 2)) / np.diff(keep)
    motion = np.abs(np.diff(output[keep], axis=0)).mean((1, 2)) / np.diff(keep)
    region = d[:, 64:280, 128:384]
    error_face = np.abs(np.diff(region, axis=0)).mean((1, 2)) / np.diff(keep)
    mse = np.square(d, dtype=np.float32).mean(dtype=np.float64)
    at = np.searchsorted(keep, np.arange(16, len(output), 16)) - 1
    return {
        "psnr": float(10 * np.log10(255**2 / max(mse, 1.0e-12))),
        "all_error": float(error.mean()),
        "all_p95": float(np.percentile(error, 95)),
        "join_error": error[at].tolist(),
        "join_step": motion[at].tolist(),
        "join_face": error_face[at].tolist(),
    }


def main(job):
    import av
    from inputs import ROOT

    source = ROOT.parent / job
    clips = [
        json.loads(line) for line in (source / "clips.jsonl").read_text().splitlines()
    ]
    if len(clips) != json.loads((source / "complete.json").read_text())["clips"]:
        raise ValueError("Missing input clips")
    n = 0
    order = random.Random(17112)
    with (ROOT / "coded.jsonl").open("x") as fp:
        for row in clips:
            if row["method"] not in ("checkpoint", "balance"):
                continue
            full = np.load(
                source / (row["full_sha"] + ".npy"), mmap_mode="r", allow_pickle=False
            )
            if (
                len(full) % 32
                or full.shape[1:] != (384, 512, 3)
                or full.dtype != np.uint8
                or hashlib.sha256(full).hexdigest() != row["full_sha"]
            ):
                raise ValueError("Changed input")
            original = np.stack([plane(f) for f in full])
            labels = {k: row[k] for k in ("method", "key", "shift")}
            for span in order.sample(SPANS, len(SPANS)):
                output, sizes, ms = score(full, span)
                print(
                    json.dumps(
                        dict(
                            **labels,
                            span=span,
                            sizes=sizes,
                            ms=ms,
                            **metrics(original, output),
                        ),
                        allow_nan=False,
                    ),
                    file=fp,
                )
                n += 1
            if n % 32 == 0:
                print("scored", n, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "job": job, "av": av.__version__})
    )


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
