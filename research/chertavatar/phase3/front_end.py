"""Time just the pinned audio encoder with matched incoming windows."""

import random

import fixed as f
import numpy as np
import torch
from inputs import ASSETS, digest
from ltx_core.model.audio_vae import encode_audio
from ltx_core.types import Audio

from . import thermal
from .prepared import Prepared
from .waveform import TRACK


def stimuli(device):
    source = ASSETS / "drift.pcm"
    if digest(source) != TRACK:
        raise ValueError("Wrong waveform")
    size = f.FS * 71
    speech = np.fromfile(source, dtype="<i2", count=160 * f.FS)
    samples = {"zero": np.zeros(size, np.int16)}
    for key, i in (("past", 0), ("now", 40 * f.FS), ("ahead", -1)):
        x = samples["zero"].copy()
        x[i] = 1
        samples[key] = x
    for i in (0, 13, 32, 48, 79):
        samples[f"speech{i}"] = speech[i * f.FS : i * f.FS + size]
    return {
        name: Audio(
            (torch.as_tensor(x, device=device).float() / 32768)[None, None].repeat(
                1, 2, 1
            ),
            48000,
        )
        for name, x in samples.items()
    }


@torch.inference_mode()
def main():
    b = f.start()
    audio = stimuli(b.device)
    encoder = b.modules.audio_encoder
    rng = random.Random(65021)
    with torch.autocast("cuda", dtype=b.dtype):
        gold = {name: encode_audio(x, encoder) for name, x in audio.items()}
        methods = {"stock": encode_audio}
        faults = {}
        for tag, options in (
            ("mel", {"sinc": False}),
            ("sinc", {}),
            ("cached", {"zero": True}),
            ("graph", {"zero": True, "graph": True}),
        ):
            try:
                fn, ms = f.timed(
                    lambda cfg=options: Prepared(encoder, audio["zero"], **cfg)
                )
            except (RuntimeError, ValueError) as exc:
                if tag != "graph":
                    raise
                faults[tag] = type(exc).__name__
                print("Graph preparation failed", str(exc)[:420], flush=True)
                continue
            methods[tag] = fn
            f.append("setup.jsonl", {"method": tag, "ms": ms})
        for fn in methods.values():
            for name, signal in audio.items():
                fn(signal, encoder)
        before = thermal.sample()
        n = 0
        for rep in range(12):
            order = [(m, s) for m in methods for s in audio]
            rng.shuffle(order)
            for m, s in order:
                z, ms = f.timed(methods[m], audio[s], encoder)
                same = torch.equal(z, gold[s])
                delta = float((z.float() - gold[s].float()).abs().max())
                f.append(
                    "encoder.jsonl",
                    {
                        "method": m,
                        "case": s,
                        "rep": rep,
                        "ms": ms,
                        "exact": same,
                        "error": delta,
                    },
                )
                n += 1
        for name in ("cached", "graph"):
            if name not in methods:
                continue
            method = methods[name]
            if method.hits != 13 or method.calls != 117 or method.bypass:
                raise ValueError("Wrong zero detection")
        f.write(
            "complete.json",
            {
                "rows": n,
                "thermal_us": thermal.verify(before, thermal.sample()),
                "failed": faults,
                "methods": list(methods),
            },
        )


if __name__ == "__main__":
    main()
