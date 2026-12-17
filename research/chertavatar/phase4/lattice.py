"""What broke the box transfer test? Compare exact and inferred sampler phase.

All filter fitting uses only the original still. The blind arm sees one
decoded frame to choose a bank and locks that choice for the segment.
"""

import argparse
import hashlib
import json
import os
import sys
from functools import lru_cache

import numpy as np

from . import reconstruct
from .receiver import codec_fit, references

MODES = ("pillow", "lanczos", "rate", "boxAligned", "boxPhase", "blind")
RATIOS = (20, 30)


def phase_score(y):
    """Signed change in neighbor distance over the four sampling phases.

    When reducing five pixels to four, Pillow BOX uses centers [0,1.5,3,4]
    on an interior ramp. First two gaps are larger. Clip the largest edges,
    take the difference on the same number of samples and pool both axes.
    """
    if y.ndim != 2 or min(y.shape) < 8 or any(n % 4 for n in y.shape):
        raise ValueError("Expected a full grayscale 4x4 lattice")
    groups = np.zeros(4, dtype=np.float64)
    for a in (y, y.T):
        steps = abs(np.diff(a.astype(np.float32), axis=1))[:, :-3]
        groups += np.minimum(steps, 32).reshape(-1, 4).mean(0, dtype=np.float64)
    return float((groups[:2].sum() - groups[2:].sum()) / max(1e-8, groups.sum()))


def choose(scores, actual):
    """Only switch with evidence for the offset averaging grid."""
    normal, offset = scores
    if not np.isfinite([normal, offset, actual]).all():
        raise ValueError("Invalid phase calibration")
    return bool(offset > normal and actual > max(0.0, 0.5 * (normal + offset)))


@lru_cache(maxsize=4)
def filters(person, crf):
    from phase3.detail import OutputHead
    from phase3.directional import fit

    data = references(person, crf, box=True)
    normal = np.mean([phase_score(lo) for lo, _ in references(person, crf)])
    offset = phase_score(data[0][0])
    ops = {"rate": codec_fit(person, crf)}
    for method, free in (("boxAligned", False), ("boxPhase", True)):
        ops[method] = OutputHead(
            fit(data, orient=False, variance=0.0, asymmetric=free), "cpu"
        )
    return ops, (float(normal), offset)


def heldout(root):
    from phase3.score_iqa import verify
    from phase3.score_output import PEOPLE

    d = root.parent / "rgb640"
    prev = root.parent / "cyclewide"
    done = json.loads((d / "complete.json").read_text())
    past = json.loads((prev / "complete.json").read_text())
    profiles = [json.loads((c / "protocol.json").read_text()) for c in (d, prev)]
    calls = done["calls"]
    if (
        not done["checkpoint_exact"]
        or not done["state_equal"]
        or done["eager"]
        or len(calls) != 9
        or {x["portrait"] for x in calls[:-1]} != PEOPLE
        or any(
            profiles[0][k] != profiles[1][k]
            for k in ("order", "ticks", "seed", "width", "height", "waveform")
        )
        or not all(
            a["combined"] == b["combined"] and a["previous"] == b["previous"]
            for a, b in zip(calls, past["calls"], strict=True)
        )
    ):
        raise ValueError("The eight raw 640 targets must match the existing cycle")
    for r in calls[:-1]:
        who = r["portrait"]
        v = verify(d / (who + ".npy"), r["combined"])
        if v.shape != (profiles[0]["ticks"], 480, 640, 3):
            raise ValueError("Unexpected target shape")
        yield {"key": who, "portrait": who, "shift": 0, "offset": 0}, v


def generate(source, confirm):
    from phase3.score_wire import pairs

    if confirm:
        yield from heldout(source)
    else:
        for row, _, target in pairs(False, "joint"):
            yield row, target


def materialize(op, x):
    import torch

    return np.concatenate(
        [op(torch.from_numpy(x[j : j + 8])).numpy() for j in range(0, len(x), 8)]
    )


def run(root, confirm):
    from PIL import Image

    from phase3.score_wire import START, encode

    from .keyframe import verify

    n = 0
    with (root / "samples.jsonl").open("x") as output:
        for row, target in generate(root, confirm):
            first = START + row["offset"]
            ref = target[(np.arange(len(target)) + first) % 25 != 24]
            for kind in (
                ["bicubic", "box", "bilinear"] if confirm else ["bicubic", "box"]
            ):
                down = reconstruct.resize(
                    target, getattr(Image.Resampling, kind.upper()), (512, 384)
                )
                for crf in RATIOS:
                    bits = encode(down, crf)
                    img, ok = verify(bits, len(target), "base")
                    if not ok:
                        raise ValueError("Invalid coded input")
                    low = img[(np.arange(len(target)) + first) % 25 != 24]
                    ops, scores = filters(row["portrait"], crf)
                    actual = phase_score(
                        np.asarray(Image.fromarray(low[0]).convert("L"))
                    )
                    selected = choose(scores, actual)
                    results = {}
                    examples = [ref[len(ref) // 2]]
                    for name in MODES:
                        if name == "blind":
                            values = results["boxPhase" if selected else "rate"]
                        else:
                            y = (
                                materialize(ops[name], low)
                                if name in ops
                                else reconstruct.render(name, low, row["portrait"], crf)
                            )
                            values = reconstruct.score(y, ref)
                            results[name] = values
                            examples.append(y[len(y) // 2].copy())
                            del y
                        record = {
                            "key": row["key"],
                            "shift": row["shift"],
                            "mode": kind,
                            "crf": crf,
                            "method": name,
                            "frames": len(ref),
                            "bytes": len(bits),
                            "signature": hashlib.sha256(bits).hexdigest(),
                            "offset_filter": selected,
                            "nominal": scores[0],
                            "shifted": scores[1],
                            "observed": actual,
                            **values,
                        }
                        print(json.dumps(record, allow_nan=False), file=output)
                        n += 1
                    if confirm and row["key"] in ("call07", "call02"):
                        reconstruct.save(root, f"{row['key']}-{kind}-{crf}", examples)
            print(n, row["key"], row["shift"], flush=True)
            output.flush()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av
    import torch
    from inputs import ROOT

    torch.set_num_threads(3)
    with torch.inference_mode():
        n = run(ROOT, args.confirm)
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": n, "codec": av.__version__, "confirm": args.confirm})
    )


if __name__ == "__main__":
    main()
