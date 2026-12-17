"""Fixed byte calibration of three ways to obtain a 640-wide display."""

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from inputs import ROOT

from . import score_iqa
from .detail import OutputHead, calibrate, constrain, cubic
from .score_wire import CANDIDATES, START, encode, fidelity, pairs, records

PEOPLE = {f"call{i:02d}" for i in (2, 3, 4, 6, 7, 8, 9, 10)}
ADJUSTED = ("half", "bounded")


@lru_cache(maxsize=8)
def layer(name, portrait):
    if portrait not in PEOPLE or name not in {"cubic", "strength", *ADJUSTED}:
        raise ValueError("Use a known display filter and portrait")
    image = (
        Path(__file__).resolve().parents[3]
        / "realtime"
        / "demo-avatars"
        / (portrait + ".png")
    )
    coeff = cubic() if name == "cubic" else calibrate(image, mixed=True, adaptive=True)
    if name in ADJUSTED:
        coeff = constrain(coeff, preserve_mean=name == "bounded")
    return OutputHead(coeff, "cpu")


def variants(low, high, portrait, study="rate"):
    import torch

    filters = () if study == "adjust" else ("cubic", "strength")
    if study == "gpu":
        filters = ("bounded",)
    elif study != "rate":
        filters += ADJUSTED
    for name in filters:
        read = layer(name, portrait)
        result = np.empty((len(low), 480, 640, 3), np.uint8)
        for i in range(0, len(low), 16):
            x = torch.from_numpy(low[i : i + 16].copy())
            result[i : i + 16] = read(x).numpy()
        yield name, result
    if study == "rate":
        yield "native640", high


def select():
    records = []
    for clip, low, high in pairs(True, "joint"):
        base = len(encode(low, 20))
        for name, x in variants(low, high, clip["portrait"]):
            for crf in CANDIDATES:
                records.append(
                    {
                        "method": name,
                        "key": clip["key"],
                        "shift": clip["shift"],
                        "crf": crf,
                        "base": base,
                        "large": len(encode(x, crf)),
                    }
                )
    settings = {"base": 20}
    for name in ("cubic", "strength", "native640"):

        def error(crf, name=name):
            at = [m for m in records if m["method"] == name and m["crf"] == crf]
            return abs(np.log(sum(m["large"] for m in at) / sum(m["base"] for m in at)))

        settings[name] = min(CANDIDATES, key=error)
    (ROOT / "protocol.json").write_text(
        json.dumps({"settings": settings, "rows": records}, allow_nan=False)
    )
    print(settings, flush=True)
    return settings


def measure(rgb, start):
    from PIL import Image

    from .display_codec import measures

    x = rgb[(np.arange(len(rgb)) + start) % 25 != 24]
    if x.shape[2] == 512:
        x = np.stack(
            [
                np.asarray(
                    Image.fromarray(r).resize((640, 480), Image.Resampling.BICUBIC)
                )
                for r in x
            ]
        )
    return measures(x)


def sessions():
    folder = ROOT.parent / "cycle"
    spec = json.loads((folder / "protocol.json").read_text())
    done = json.loads((folder / "complete.json").read_text())
    calls = done["calls"]
    if not (
        spec["width"] == 512
        and spec["height"] == 384
        and len(calls) == 9
        and calls[0]["combined"] == calls[-1]["combined"]
        and {x["portrait"] for x in calls[:-1]} == PEOPLE
        and done["state_equal"]
        and done["checkpoint_exact"]
    ):
        raise ValueError("The portrait cycle did not reproduce")
    for call in calls[:-1]:
        key = call["portrait"]
        values = score_iqa.verify(folder / (key + ".npy"), call["combined"])
        if len(values) != spec["ticks"] or values.shape[2] != 512:
            raise ValueError("Unexpected portrait sequence")
        yield {"key": key, "portrait": key, "shift": 0, "offset": 0}, values, None


def gpu():
    """Check the integrated output of the H100 against the CPU filter."""
    from PIL import Image

    from phase2.codec_probe import decoded

    path = ROOT.parent / "bounded"
    entries = [json.loads(s) for s in (path / "clips.jsonl").read_text().splitlines()]
    target = {(r["key"], r["shift"]): r for r in entries if r["method"] == "bounded5"}
    if len(target) != 32 or len(entries) != 96:
        raise ValueError("Expected 32 matched desktop outputs")
    with (ROOT / "parity.jsonl").open("x") as log:
        for calibration in (True, False):
            for k, r in records("bounded", calibration, "joint").items():
                z = target[k]
                if any(
                    r[j] != z[j]
                    for j in (
                        "seed",
                        "offset",
                        "portrait",
                        "noise_sha",
                        "latent_sha",
                        "pause",
                    )
                ):
                    raise ValueError("The readout changed the source motion")
                a, b = [
                    score_iqa.verify(path / (u["digest"] + ".npy"), u["digest"])
                    for u in (r, z)
                ]
                if a.shape != (len(b), 384, 512, 3) or b.shape[1:] != (480, 640, 3):
                    raise ValueError("Unexpected output geometry")
                ((name, cpu),) = variants(a, None, r["portrait"], "gpu")
                if name != "bounded":
                    raise ValueError("Wrong display treatment")
                diff = np.abs(cpu.astype(np.int16) - b)
                row = {
                    "key": r["key"],
                    "shift": r["shift"],
                    "changed": int(np.count_nonzero(diff)),
                    "max_error": int(diff.max()),
                    "values": int(diff.size),
                }
                print(json.dumps(row), file=log, flush=True)
                if calibration and r["shift"] == 0:
                    # Lossless export after decoding the actual research codecs.
                    index = score_iqa.samples(len(a), START + r["offset"])[3]
                    pair = []
                    for array, crf in ((a, 20), (b, 22)):
                        rgb = next(
                            x
                            for j, x in enumerate(decoded(encode(array, crf)))
                            if j == index
                        )
                        pic = Image.fromarray(rgb)
                        if array.shape[2] == 512:
                            pic = pic.resize((640, 480), Image.Resampling.BICUBIC)
                        pair.append(np.asarray(pic))
                    Image.fromarray(np.concatenate(pair, axis=1)).save(
                        ROOT / (r["portrait"] + ".webp"), lossless=True
                    )
                if not calibration:
                    yield r, a, b


def main(study):
    if os.environ.get("CHERT_TORCH_PACKAGES"):
        sys.path.append(os.environ["CHERT_TORCH_PACKAGES"])
    import av

    from phase2.codec_probe import decoded

    settings = select() if study == "rate" else {"half": 22, "bounded": 22}
    if study == "portraits":
        settings.update(base=20, cubic=22, strength=22)
    if study == "gpu":
        settings = {"bounded": 22}
        observations = gpu()
    elif study == "portraits":
        observations = sessions()
    else:
        observations = pairs(False, "joint")
    model = score_iqa.evaluator()
    count = 0
    with (ROOT / "scores.jsonl").open("x") as out:
        for r, x, y in observations:
            start = START + r["offset"]
            keep = score_iqa.samples(len(x), start)
            options = (
                [("bounded", y)]
                if study == "gpu"
                else [("base", x), *variants(x, y, r["portrait"], study)]
            )
            for method, data in options:
                if method not in settings:
                    continue
                crf = settings[method]
                bits = encode(data, crf)
                rgb = np.stack(list(decoded(bits)))
                psnr, temporal = fidelity(data, rgb, r["offset"])
                stats = measure(rgb, start)
                for vote in score_iqa.quality(rgb[keep], model):
                    row = dict(
                        key=r["key"],
                        shift=r["shift"],
                        method=method,
                        crf=crf,
                        size=len(bits),
                        frames=len(data),
                        psnr=psnr,
                        residual=temporal,
                        **stats,
                        **vote,
                    )
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    count += 1
            print(r["key"], r["shift"], count, flush=True)
    (ROOT / "complete.json").write_text(
        json.dumps(
            {
                "rows": count,
                "settings": settings,
                "codec": av.__version__,
                "weights": score_iqa.SHA,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--study", choices=("rate", "adjust", "portraits", "gpu"), default="rate"
    )
    main(parser.parse_args().study)
