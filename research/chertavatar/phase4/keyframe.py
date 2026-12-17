"""Isolate and move the reset in the exact same video stream.

Keep the stored 25 Hz timebase. Evaluate only the displayed pictures,
including the first available sample after a skipped frame.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from .light_probe import changes, region, round_trip, values

CONFIGS = {
    "base": "",
    "shift": "",
    "long": "",
    "idr": "keyint=64:min-keyint=64:scenecut=0",
    "equal": "ipratio=1.0",
    "fine": "ipratio=1.8",
    "variance": "aq-mode=2",
}
OPTIONS = ("base", "idr", "equal", "fine", "variance")


def cuts(method, n):
    if method not in CONFIGS or n < 1:
        raise ValueError("Unknown encoder or empty video")
    if method == "long":
        return list(range(128, n, 128))
    return list(range(48 if method == "shift" else 64, n, 64))


def split(bits):
    cursor = 0
    while cursor < len(bits):
        size = int.from_bytes(bits[cursor : cursor + 4], "big")
        end = cursor + 4 + size
        if size == 0 or end > len(bits):
            raise ValueError("Invalid packet")
        yield bits[cursor:end]
        cursor = end


def encode(rgb, method, crf):
    from video_codec import _h264, _packet, dimensions

    chunks = []
    marks = cuts(method, len(rgb))
    last = 0
    for stop in ([] if method == "idr" else marks) + [len(rgb)]:
        c = _h264(size=dimensions(rgb))
        c.options = {**c.options, "crf": str(crf)}
        if CONFIGS[method]:
            c.options = {**c.options, "x264-params": CONFIGS[method]}
        chunks.append(_packet(c, rgb[last:stop]))
        last = stop
    return b"".join(chunks)


def verify(bits, n, method):
    from phase2.codec_probe import decoded

    index = list(split(bits))
    if len(index) != n:
        raise ValueError("Encoder did not immediately return one picture")
    output = np.stack(list(decoded(bits)))
    last = 0
    independent = True
    for stop in cuts(method, n) + [n]:
        try:
            part = np.stack(list(decoded(b"".join(index[last:stop]))))
            if not np.array_equal(part, output[last:stop]):
                independent = False
        except ValueError:
            independent = False
        last = stop
    if len(output) != n:
        raise ValueError("Not all frames were decoded")
    return output, independent


def full(row, raw, methods, crf, iq=None):
    from phase3 import score_iqa
    from phase3.score_output import measure
    from phase3.score_wire import START, fidelity

    n = len(raw)
    start = START + row["offset"]
    keep = np.flatnonzero((np.arange(n) + start) % 25 != 24)
    baseline = region(values(round_trip(raw)), keep)

    def at(m):
        idx = np.searchsorted(keep, cuts(m, n))
        return np.isin(np.arange(1, len(keep)), idx)

    for method in methods:
        t = time.perf_counter()
        bits = encode(raw, method, crf)
        ms = 1000 * (time.perf_counter() - t)
        rgb, independent = verify(bits, n, method)
        score = measure(rgb, start)
        psnr, err = fidelity(raw, rgb, row["offset"])
        x = {
            "key": row["key"],
            "shift": row["shift"],
            "method": method,
            "bytes": len(bits),
            "frames": n,
            "ticks": len(keep),
            "independent": independent,
            "ms": ms,
            "psnr": psnr,
            "temporal": err,
            "detail": score["detail"],
            "wall": score["wall"],
            "motion": score["motion"],
        }
        for k, a in region(values(rgb), keep).items():
            b = baseline[k]
            stats = changes(a, keep, at(method), b)
            diff = np.abs(np.diff(a) - np.diff(b))
            for item in ("seam", "excess", "step", "peak", "jump"):
                x[k + "_" + item] = stats[item]
            for m in ("base", "shift"):
                flags = at(m)
                if not flags.any():
                    raise ValueError("Both virtual cuts must be present")
                x[k + "_" + m] = float(diff[flags].mean())
        if iq is not None:
            for metric in score_iqa.quality(rgb[score_iqa.samples(n, start)], iq):
                x["quality" + str(metric["width"])] = metric["mean"]
        yield x


def choose(data):
    cells = {}
    for m in CONFIGS:
        subset = [z for z in data if z["method"] == m]
        if len(subset) != 8 or len({(row["key"], row["shift"]) for row in subset}) != 8:
            raise ValueError("Need eight starts per choice")
        cells[m] = (
            np.median([z["all_excess"] for z in subset]),
            np.mean([z["all_seam"] for z in subset]),
            sum(z["bytes"] for z in subset),
            all(z["independent"] for z in subset),
        )
    best, _, _, _ = cells["base"]
    method = "base"
    for m in OPTIONS[1:]:
        e, s, size, ok = cells[m]
        if (
            ok
            and 0.90 <= size / cells["base"][2] <= 1.10
            and s <= cells["base"][1]
            and e < best
        ):
            best, method = e, m
    return method


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av
    import torch
    from inputs import ROOT

    from phase3 import score_iqa
    from phase3.score_output import layer, sessions
    from phase3.score_wire import pairs

    methods = list(CONFIGS)
    model = None
    if args.confirm:
        experiment = ROOT.parent / "reset"
        selected = choose(
            [
                json.loads(r)
                for r in (experiment / "light.jsonl").read_text().splitlines()
            ]
        )
        if selected != json.loads((experiment / "complete.json").read_text())["choice"]:
            raise ValueError("Different calibration")
        methods = list(dict.fromkeys(["base", "shift", "long", selected]))
        model = score_iqa.evaluator()
    n = 0
    data = []
    with (ROOT / "light.jsonl").open("x") as stream:
        plans = (
            (sessions(), pairs(False, "joint"))
            if args.confirm
            else (pairs(True, "joint"),)
        )
        for group in plans:
            for row, x, _ in group:
                filt = layer("bounded", row["portrait"])
                raw = np.concatenate(
                    [
                        filt(torch.from_numpy(x[i : i + 16].copy())).numpy()
                        for i in range(0, len(x), 16)
                    ]
                )
                for metrics in full(row, raw, methods, 22, model):
                    data.append(metrics)
                    print(json.dumps(metrics, allow_nan=False), file=stream)
                    n += 1
                stream.flush()
                print(row["key"], row["shift"], n, flush=True)
    result = {
        "rows": n,
        "codec": av.__version__,
        "crf": 22,
        "methods": methods,
        "choice": selected if args.confirm else choose(data),
        "weights": score_iqa.SHA if model else None,
    }
    (ROOT / "complete.json").write_text(json.dumps(result))
    print(result, flush=True)


if __name__ == "__main__":
    main()
