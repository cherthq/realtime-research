"""Unheard audio controls. No changes to previously emitted samples or pictures."""

from dataclasses import replace

import numpy as np

from .unheard import CUTS, FS, audible

SEED = 812819
TRIALS = {
    "back": ("full", "heard", "recode", "archive", "flush", "late"),
    "front": ("full", "heard", "recode", "tail", "all", "shift", "oracle"),
}
FUTURES = ("idle", "next")


def waveform(x, ms, mode):
    """Each second-half variant shares the same committed 16-tick prefix."""
    v = audible(x, ms)
    if mode in ("recode", "archive"):
        return v
    if mode == "flush":
        v[16 * FS :] = 0
    elif mode == "late":
        end = 16 * FS + (ms + 120) * 48
        v[:end] = x[:end]
    else:
        raise ValueError(mode)
    return v


def back(state, x, ms, mode, encode):
    if mode == "full":
        return state
    clean = audible(x, ms)
    pcm = state[3] if mode == "archive" else clean[: 32 * FS].copy()
    v, a = state[5]
    a = a.clone()
    a[:, :, 16:].copy_(encode(waveform(x, ms, mode)))
    return *state[:3], pcm, state[4], (v, a), state[6]


def prefix_input(x):
    """What reaches the codec on a first-half generation, including lookahead."""
    if x.shape != (39 * FS,):
        raise ValueError("Bad front packet")
    return np.concatenate((x[16 * FS :], np.zeros(16 * FS, np.int16)))


def interval(ms, kind):
    """Drop only entire positions that the receiver did not hear."""
    if ms not in CUTS:
        raise ValueError(ms)
    done = (ms + 39) // 40
    if kind == "tail":
        return done, 16
    if kind == "shift":
        return 0, 16 - done
    if kind in ("all", "oracle"):
        return 0, 16
    raise ValueError(kind)


def audio_slots(kv):
    """Only keys and values whose source modality is audio."""
    # The underlying attention order must be vv, aa, va, av for all four steps.
    if {i for i, _ in kv} != {0, 1, 2, 3}:
        raise ValueError("Expected four steps")
    slots = {k: pair for k, pair in kv.items() if k[1] % 4 in (1, 2)}
    if (
        not slots
        or len(slots) * 2 != len(kv)
        or any(
            len(pair) != 2 or any(t.shape[1] != 16 for t in pair)
            for pair in slots.values()
        )
    ):
        raise ValueError("Unexpected projection geometry")
    return slots


def graft(kv, donor, ms, mode):
    """Copy on write. Never edit a tensor reachable from a saved prefix."""
    import torch

    start, end = interval(ms, mode)
    slots = audio_slots(kv)
    if slots.keys() != donor.keys():
        raise ValueError("Incomplete donor")
    out = dict(kv)
    for key, pair in slots.items():
        out[key] = tuple(
            torch.cat((x[:, :start], y[:, start:end], x[:, end:]), dim=1)
            for x, y in zip(pair, donor[key], strict=True)
        )
    return out


def front(p, x, ms, mode, encode, donor):
    if mode == "full":
        return p
    samples = prefix_input(audible(x, ms))
    acoustic = encode(samples)
    kv = p.kv if mode == "recode" else graft(p.kv, donor, ms, mode)
    return replace(
        p, pcm=samples[: 16 * FS].copy(), latents=(p.latents[0], acoustic), kv=kv
    )
