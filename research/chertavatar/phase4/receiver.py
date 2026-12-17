"""Display-only 640 experiment. All methods see the same decoded 512 video.

One result at a time on the CPU. No reference labels, future packets,
state, second encode or new data. Compare against the original enlargement
both before and after moving it to the receiving side.
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ARMS = ("cubic", "bounded", "strength", "coded")


def references(person, crf, *, box=False):
    from PIL import Image

    from phase2.codec_probe import decoded
    from phase3.score_output import PEOPLE
    from phase3.score_wire import encode

    if person not in PEOPLE:
        raise ValueError("Unrecognized portrait")
    src = (
        Path(__file__).resolve().parents[3]
        / "realtime/demo-avatars"
        / (person + ".png")
    )
    with Image.open(src) as f:
        x = f.convert("RGB")
    if x.size != (640, 480):
        raise ValueError("Need the original 640 reference")
    crops = []
    for filt in (
        (Image.Resampling.BOX,)
        if box
        else (
            Image.Resampling.BICUBIC,
            Image.Resampling.BILINEAR,
            Image.Resampling.LANCZOS,
        )
    ):
        frame = np.asarray(x.resize((512, 384), filt))
        (first,) = decoded(encode(frame[None], crf))
        crops.append(
            (
                np.asarray(Image.fromarray(first).convert("L")),
                np.asarray(x.convert("L")),
            )
        )
    return crops


def codec_fit(person, crf=20):
    from phase3.detail import OutputHead
    from phase3.directional import fit

    return OutputHead(fit(references(person, crf), orient=False, variance=0.0), "cpu")


def report(row, src, model, rng):
    import torch

    from phase3 import score_iqa
    from phase3.score_output import layer, measure
    from phase3.score_wire import START, encode

    from .keyframe import verify

    people = row["portrait"]
    stream = encode(src, 20)
    lr, ok = verify(stream, len(src), "base")
    if not ok:
        raise ValueError("512 stream needs independent GOPs")
    start = START + row["offset"]
    picks = score_iqa.samples(len(lr), start)
    meta = {
        "key": row["key"],
        "shift": row["shift"],
        "bytes": len(stream),
        "frames": len(lr),
    }
    q = list(score_iqa.quality(lr[picks], model))
    ref = measure(lr, start)
    yield (
        {
            **meta,
            "method": "input",
            "quality": q[1]["mean"],
            "native": q[0]["mean"],
            **ref,
        },
        [],
    )
    heads = {}
    inputs = torch.from_numpy(lr)
    setup = {}
    times = {arm: [] for arm in ARMS}
    outputs = {arm: np.empty((len(lr), 480, 640, 3), np.uint8) for arm in ARMS}
    # Avoid inter-portrait cache effects even when two clips use one reference.
    layer.cache_clear()
    for m in ARMS:
        t = time.perf_counter()
        heads[m] = codec_fit(people) if m == "coded" else layer(m, people)
        setup[m] = (time.perf_counter() - t) * 1000
        heads[m](inputs[:1])
    order = list(ARMS)
    for tick in range(len(lr)):
        rng.shuffle(order)
        img = inputs[tick : tick + 1]
        for m in order:
            t = time.perf_counter()
            outputs[m][tick] = heads[m](img).numpy()[0]
            times[m].append((time.perf_counter() - t) * 1000)
    for m in ARMS:
        y = outputs[m]
        # Reordering pixels in the time dimension must not change any output.
        for j in picks[::-1]:
            if not np.array_equal(heads[m](inputs[j : j + 1]).numpy()[0], y[j]):
                raise ValueError("Stateful readout or changed single frame")
        stat = measure(y, start)
        score = list(score_iqa.quality(y[picks], model))
        delta = np.asarray(times[m])
        yield (
            {
                **meta,
                "method": m,
                "quality": score[1]["mean"],
                "native": score[0]["mean"],
                **stat,
                "setup": setup[m],
                "first": delta[0],
                "p50": np.median(delta),
                "p95": np.percentile(delta, 95),
                "late": int(np.sum(delta > 1000 / 24)),
            },
            [
                {
                    "key": meta["key"],
                    "shift": meta["shift"],
                    "method": m,
                    "i": i,
                    "ms": v,
                }
                for i, v in enumerate(times[m])
            ],
        )


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av
    import torch
    from inputs import ROOT

    from phase3 import score_iqa
    from phase3.score_output import sessions
    from phase3.score_wire import pairs

    torch.set_num_threads(3)
    iq = score_iqa.evaluator()
    n = k = 0
    rng = random.Random(2901)
    with (
        (ROOT / "readout.jsonl").open("x") as a,
        (ROOT / "times.jsonl").open("x") as b,
        torch.inference_mode(),
    ):
        for source in (sessions(), pairs(False, "joint")):
            for r, x, _ in source:
                for record, traces in report(r, x, iq, rng):
                    print(json.dumps(record, allow_nan=False), file=a, flush=True)
                    for t in traces:
                        print(json.dumps(t, allow_nan=False), file=b)
                    k += len(traces)
                    n += 1
                b.flush()
                print(n, r["key"], r["shift"], k, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": n,
                "times": k,
                "codec": av.__version__,
                "crf": 20,
                "weights": score_iqa.SHA,
                "threads": torch.get_num_threads(),
                "cuda": torch.cuda.is_available(),
            }
        )
    )


if __name__ == "__main__":
    main()
