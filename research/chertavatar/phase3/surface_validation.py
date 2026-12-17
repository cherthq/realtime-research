"""Check transfer to disjoint intervals of the four existing evaluation movies.

Only frame 0 or deterministic transformed views of frame 0 enter setup.
No features or picture data are saved. This measures reconstruction, not
speaker behavior, restored identity or synthesis from audio.
"""

import time

import av
import numpy as np
import torch
from fixed import RELEASE, WEIGHTS, append, write
from inputs import ASSETS, cases, digest
from ltx_pipelines.utils.model_ledger import ModelLedger

from . import surface
from .surface_probe import FRAMES, evaluate, motion, trace

STARTS = (40, 88, 132)
VALIDATION = ("burst", "subdued", "adaptive")
READOUT = {"burst": "feature", "subdued": "shrink", "adaptive": "bands"}


def blocks(source):
    result = []
    with av.open(str(source)) as movie:
        stream = movie.streams.video[0]
        if stream.average_rate != 25 or (stream.width, stream.height) != (512, 384):
            raise ValueError("Unexpected video clock")
        # Reconstruction intervals count available images from frame zero.
        # One of the original containers starts its video track at 40 ms.
        origin = stream.start_time * stream.time_base
        for i, frame in enumerate(movie.decode(stream)):
            if (
                frame.pts is None
                or abs(frame.pts * frame.time_base - origin - i / 25) > 1.0e-4
            ):
                raise ValueError("Missing picture")
            if i == 0 or any(a <= i < a + FRAMES for a in STARTS):
                result.append(frame.to_ndarray(format="rgb24"))
            if i == STARTS[-1] + FRAMES - 1:
                break
    if len(result) != 1 + FRAMES * len(STARTS):
        raise ValueError("Truncated material")
    values = (
        torch.from_numpy(np.stack(result))
        .float()
        .div_(127.5)
        .sub_(1.0)
        .permute(3, 0, 1, 2)
        .contiguous()
        .unsqueeze(0)
    )
    return values[:, :, :1].bfloat16(), values[:, :, 1:].split(FRAMES, dim=2)


@torch.inference_mode()
def main(*, methods=(*surface.METHODS, *VALIDATION)):
    if torch.cuda.is_available() or digest(WEIGHTS) != RELEASE:
        raise ValueError("Expected the pinned VAE on CPU")
    weights = ModelLedger(
        dtype=torch.bfloat16, device=torch.device("cpu"), checkpoint_path=str(WEIGHTS)
    )
    enc, dec = weights.video_encoder(), weights.video_decoder()
    movie_keys = list(dict.fromkeys(d["video_sha"] for d in cases()))
    if len(movie_keys) != 4:
        raise ValueError("Include four independent source clips")
    by_hash = {d["video_sha"]: d["source"] for d in cases()}

    def encode(x):
        return trace(dec, enc(x.bfloat16()))

    total = 0
    for k, sha in enumerate(movie_keys, 1):
        t = time.monotonic()
        portrait, periods = blocks(
            ASSETS / "continuous" / by_hash[sha] / "reference.mp4"
        )
        still = surface.Readout.fit(portrait, *encode(portrait))
        # One additional setup decode. Calibration sees only the first still,
        # never the later evaluation intervals.
        altered = surface.Readout.from_view(portrait, motion, encode)
        for begin, movie in zip(STARTS, periods, strict=True):
            rgb, h = encode(movie)
            for name in methods:
                readout = altered if name in VALIDATION else still
                restored = readout.apply(READOUT.get(name, name), rgb, h)
                append(
                    "scores.jsonl",
                    dict(
                        case=f"case-{k}",
                        tick=begin,
                        method=name,
                        **evaluate(restored, movie, rgb),
                    ),
                )
                total += 1
            print(k, begin, round(time.monotonic() - t, 1), total, flush=True)
        del still, altered
    write(
        "complete.json",
        {
            "n": total,
            "nframes": FRAMES,
            "holdout": list(STARTS),
            "calibration": [0],
            "videos": movie_keys,
            "weights": RELEASE,
            "release": False,
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--preserve", choices=("portrait", "video"))
    panel = parser.parse_args().preserve
    if panel is None:
        main()
    else:
        from . import surface_probe

        run = surface_probe.main if panel == "portrait" else main
        run(methods=("stock", "shrink", *surface.PRESERVE))
