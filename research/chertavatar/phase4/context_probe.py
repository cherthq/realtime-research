"""Measure lost context with the checkpoint's audio VAE, in isolation on CPU."""

import argparse
import time

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_sweep import pcm, shifted
from realtime.gpu.avatarforever import A2VidDistilledPipeline, Audio, encode_audio


def encode(encoder, items):
    assert len(items) and len(items) <= 8
    pcm16 = np.stack(items).reshape(len(items), 71 * f.FS)
    w = torch.from_numpy(pcm16.astype(np.float32) / 32768)
    z = encode_audio(Audio(w[:, None].repeat(1, 2, 1), 48000), encoder)
    if tuple(z.shape) != (len(items), 8, 72, 16) or not torch.isfinite(z).all():
        raise ValueError("Unexpected checkpoint audio geometry")
    return z.float().transpose(1, 2).flatten(2).numpy()


def impulses(enc):
    """Perturb a single 40-ms interval. Read the next 32 conditioning rows."""
    zero = np.zeros((71, f.FS), np.int16)
    t = np.arange(f.FS) / f.FS
    signal = np.rint(
        6000 * np.hanning(f.FS) * np.sin(2 * np.pi * (9 * t + 50 * t**2))
    ).astype(np.int16)
    baseline = None
    count = 0
    for start in range(0, 39, 6):
        seq = [zero.copy()]
        for tick in range(start, min(start + 6, 39)):
            wav = zero.copy()
            wav[32 + tick] = signal
            seq.append(wav)
        while len(seq) < 7:
            seq.append(zero.copy())
        z = encode(enc, seq)[:, 39:71]
        if baseline is not None and not np.array_equal(z[0], baseline):
            raise ValueError("Quiet control changed")
        baseline = z[0].copy()
        for tick in range(start, min(start + 6, 39)):
            energy = np.mean((z[1 + tick - start] - baseline) ** 2, axis=-1)
            f.append("influence.jsonl", {"tick": tick, "energy": energy.tolist()})
            count += 1
    return count


def speech(enc):
    """Same original speech and two real 16-tick windows with and without lookahead."""
    chosen = {}
    for d in cases():
        chosen.setdefault(d["pcm_sha"], d)
    if len(chosen) != 4:
        raise ValueError("Expected four distinct source waveforms")
    count = 0
    for idx, case in enumerate(chosen.values(), 1):
        for phase in [0, 8, 16, 24]:
            d = shifted(case, phase)
            x = pcm(d)
            for block in [d["block"] - 32, d["block"], d["block"] + 32]:
                x0 = x[(block - 32) * f.FS : (block + 39) * f.FS].reshape(71, f.FS)
                # A 32-row target gets exactly the normal 7 ticks on the right.
                group = [x0, np.zeros_like(x0)]
                for start in (0, 16):
                    for look in (7, 3, 0):
                        wav = x0.copy()
                        wav[32 + start + 16 + look :] = 0
                        group.append(wav)
                z = encode(enc, group)
                if not np.array_equal(z[0], z[5]):
                    raise ValueError("Duplicate 32+7 target changed")
                for side, start in enumerate((0, 16)):
                    for i, look in enumerate((7, 3, 0)):
                        got = z[2 + side * 3 + i]
                        for align in sorted({0, 7 - look}):
                            begin = 39 + start - align
                            target = z[0, begin : begin + 16]
                            quiet = z[1, begin : begin + 16]
                            decoded = got[begin : begin + 16]
                            err = np.square(decoded - target).mean(axis=-1)
                            signal = np.square(quiet - target).mean(axis=-1)
                            f.append(
                                "context.jsonl",
                                {
                                    "recording": idx,
                                    "shift": phase,
                                    "relative": block - d["block"],
                                    "start": start,
                                    "look": look,
                                    "align": align,
                                    "err": err.tolist(),
                                    "signal": signal.tolist(),
                                },
                            )
                            count += 1
        print(idx, count, flush=True)
    return count


@torch.inference_mode()
def main():
    argparse.ArgumentParser().parse_args()
    torch.set_num_threads(2)
    if torch.cuda.is_available() or f.sha(f.WEIGHTS) != f.RELEASE:
        raise ValueError("Expected CPU and pinned AvatarForever release")
    begin = time.monotonic()
    pipeline = A2VidDistilledPipeline(
        str(f.WEIGHTS), None, None, [], device=torch.device("cpu")
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        enc = pipeline.model_ledger.audio_encoder()
        ticks = impulses(enc)
        n = speech(enc)
    f.write(
        "complete.json",
        {
            "ticks": ticks,
            "rows": n,
            "base_sha": f.RELEASE,
            "seconds": time.monotonic() - begin,
            "device": "cpu",
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
