"""Frozen, hash-checked CPU evaluators. No online scoring or output imagery."""

import argparse
import csv
import json

import numpy as np

from .comparison import Movie, visible
from .intervals import DEV, TRANSFER


def ticks(block, dense):
    # Alternate among positions throughout both halves, including joins. Snap
    # omitted ticks to visible ticks within their original half.
    allowed = visible(32, block * 32)
    order = [(block * 7) % 16, 16 + (block * 7 + 3) % 16]
    if dense:
        order = [0, 2, 7, 14, 16, 20, 25, 30]
    result = []
    for j in order:
        actual = j if j in allowed else j - 1 if j % 16 else j + 1
        result.append(actual)
    if len(set(result)) != len(result) or not set(result) <= set(allowed):
        raise ValueError("Unpublished sample")
    return result


def native():
    import torch

    from phase3.score_iqa import evaluator

    torch.set_num_threads(4)
    net = evaluator()

    def evaluate(person, y):
        with torch.inference_mode():
            x = torch.from_numpy(y).permute(0, 3, 1, 2).float().div_(255)
            return torch.cat([net(q).reshape(-1) for q in x.split(4)]).numpy()

    return evaluate


def appearance(root):
    from phase3.score_features import crop, encoder, reference

    geos = json.loads((root.parent / "regions" / "regions.json").read_text())
    model = encoder()
    bank = {}

    def evaluate(person, y):
        bounds = geos[person]["region"]
        if person not in bank:
            bank[person] = model([crop(reference(person, geos), bounds)])[0]
        return model([crop(x, bounds) for x in y]) @ bank[person]

    return evaluate


def main():
    from inputs import ROOT

    ap = argparse.ArgumentParser()
    ap.add_argument("measure", choices=("native", "appearance"))
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--portraits", default=",".join(DEV + TRANSFER))
    opts = ap.parse_args()
    dense = opts.measure == "appearance"
    calc = appearance(ROOT) if dense else native()
    count = 0
    with (ROOT / "quality.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "key", "arm", "block", "tick", "score"])
        for who in opts.portraits.split(","):
            track = None
            for name in opts.methods:
                src = Movie(ROOT, who, name)
                if track is not None and not np.array_equal(src.pcm, track):
                    raise ValueError("Mismatched utterances")
                track = src.pcm
                labels = []
                frames = []
                for i in range(src.blocks):
                    t = ticks(i, dense)
                    labels.extend([(i, k) for k in t])
                    frames.extend(src.load(i)[t])
                y = np.stack(frames)
                out = np.concatenate(
                    [calc(who, y[j : j + 16]) for j in range(0, len(y), 16)]
                )
                if out.shape != (len(labels),) or not np.isfinite(out).all():
                    raise ValueError("Incomplete track")
                for (i, k), val in zip(labels, out, strict=True):
                    w.writerow([opts.measure, who, name, i, k, round(float(val), 6)])
                    count += 1
                f.flush()
                print(who, name, len(y), round(float(out.mean()), 4), flush=True)
    (ROOT / "complete.json").write_text(json.dumps(dict(samples=count, **vars(opts))))


if __name__ == "__main__":
    main()
