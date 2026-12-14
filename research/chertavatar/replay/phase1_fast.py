"""Offline middle-layer cue. Cache only the fixed quiet prompt per layer and sigma."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from fixed import FS, HEIGHT, WIDTH
from inputs import cases
from phase1_control import setup, window
from phase1_sweep import pcm, record, shifted

FAILURES = [(1, 3), (1, 4), (1, 5), (1, 6), (1, 29), (0, 31)]
GUARDS = [(0, 0), (1, 8), (0, 16), (1, 24)]


def policy(samples, arm):
    """Current 32 ticks + 7 lookahead. A cell touching speech is never altered."""
    assert samples.shape == (39 * FS,)
    active = np.mean((samples.reshape(39, FS) / 32768.0) ** 2, 1) > 10**-4.6
    strength = {"hard": 1.0, "light": 0.25, "half": 0.5, "firm": 0.75, "bounded": 0.25}[
        arm
    ]
    weights = []
    for end in range(8, 33, 8):
        if active[end - 8 : end].any():
            weights.append(0.0)
        elif arm == "bounded" and end < 32:
            # Keep an internal pause closed. Ease into speech from the left edge.
            leading = not active[: end - 8].any()
            weights.append(0.5 if leading and active[end : end + 7].any() else 1.0)
        else:
            # Soften the last quiet cell when speech is visible within the budget.
            # The final cell also tapers when the eighth future tick is unknown.
            weights.append(
                strength if active[end : end + 7].any() or end == 32 else 1.0
            )
    return tuple(weights)


class QuietBank:
    def __init__(self, b):
        self.layers = b.modules.transformer.velocity_model.transformer_blocks
        self.cache = {}

    @contextmanager
    def install(self, weights=None, *, video_mask=None, scale=None):
        touched = []
        counts = {}

        def bind(key, fn, unit):
            def apply(q, k, v, heads, mask=None):
                step = counts.get(key, 0)
                counts[key] = step + 1
                assert step < 2 and q.shape[1] in (4 * unit, 12 * unit)
                index = (key, step)
                y = fn(q, k, v, heads, mask)
                if weights is None:
                    self.cache[index] = (k.clone(), v.clone())
                    return y
                if video_mask is not None and unit == 8:
                    return y
                gain = 1.0 if scale is None else scale(key[0], step, unit)
                if not gain:
                    return y
                other_k, other_v = self.cache[index]
                assert k.shape == other_k.shape and v.shape == other_v.shape
                assert mask is None or mask.shape[-2] == 1
                base = q.shape[1] - 4 * unit
                # Work only on the selected queries. Gating and output projection
                # run once, after mixing, including for fractional weights.
                for first, stop, alpha in spans:
                    alpha *= gain
                    region = slice(base + first * unit, base + stop * unit)
                    alt = fn(q[:, region], other_k, other_v, heads, mask)
                    if video_mask is not None:
                        assert video_mask.shape == (1, unit, 1)
                        mix = video_mask.repeat(1, stop - first, 1).to(y.dtype) * alpha
                        y[:, region].lerp_(alt, mix)
                    elif alpha == 1:
                        y[:, region].copy_(alt)
                    else:
                        y[:, region].lerp_(alt, alpha)
                return y

            return apply

        spans = []
        for i, w in enumerate(weights or ()):
            if not w:
                continue
            if spans and spans[-1][1] == i and spans[-1][2] == w:
                spans[-1] = (spans[-1][0], i + 1, w)
            else:
                spans.append((i, i + 1, w))
        try:
            for i in range(16, 32):
                layer = self.layers[i]
                for obj, unit in (
                    (layer.attn2, (HEIGHT // 32) * (WIDTH // 32)),
                    (layer.audio_attn2, 8),
                ):
                    fn = obj.attention_function
                    touched.append((obj, fn))
                    obj.attention_function = bind((i, unit), fn, unit)
            yield
            assert len(counts) == 32 and set(counts.values()) == {2}
        finally:
            for obj, fn in touched:
                obj.attention_function = fn

    def prepare(self, b, h):
        f.put(b, h)
        a = f.feed(np.zeros(39 * FS, "<i2"), 0, 32)
        q = replace(b.listening.preview(a), profile="quiet")
        with self.install(), patch.object(b.listening, "preview", lambda _: q):
            f.gen(b, a)
        f.put(b, h)
        assert len(self.cache) == 64
        return sum(
            t.numel() * t.element_size() for pair in self.cache.values() for t in pair
        )


def verify_cache(b, bank, h, x):
    # Recompute the same projected prompt on speech with another portrait and RNG.
    f.put(b, h)
    for t in (0, 32):
        f.gen(b, f.feed(window(x, t), t, 32))
    a = f.feed(window(x, 64), 64, 32)
    cue = replace(b.listening.preview(a), profile="quiet")
    other = QuietBank(b)
    with other.install(), patch.object(b.listening, "preview", lambda _: cue):
        f.gen(b, a)
    assert len(other.cache) == len(bank.cache)
    assert all(f.exact(bank.cache[i], v) for i, v in other.cache.items())
    f.put(b, h)
    print("quiet cache verified", len(other.cache))


def render(b, bank, observed, t, arm):
    inp = f.feed(observed, t, 32)
    if arm == "joint":
        return f.gen(b, inp), ()
    weights = policy(observed, arm)
    if any(weights) and b.listening.preview(inp).profile != "quiet":
        with bank.install(weights):
            return f.gen(b, inp), weights
    return f.gen(b, inp), ()


def run_case(b, bank, h, d, arms, panel):
    x = pcm(d)
    hashes = set()
    for arm in arms:
        f.put(b, h)
        frames = []
        actions = []
        times = []
        for t in range(0, d["offset"] + d["restart"] + 27, 32):
            (y, w), ms = f.timed(render, b, bank, window(x, t), t, arm)
            frames.append(y.frames)
            actions.append(w)
            times.append(ms)
        hashes.add(f.hasharr(b.generator.get_state()))
        record(d, arm, np.concatenate(frames), times, actions=actions, panel=panel)
    assert len(hashes) == 1
    print(panel, d["who"], d["shift"], f.check_temp())


def challenge(b, bank, mode, row):
    """Check actual full-block outputs on both sides of the 39-tick cutoff."""
    d = shifted(row, 0)
    h = setup(b, d)
    start = d["offset"] + 38
    speech = np.tile(pcm(d)[start * FS : (start + 17) * FS], 5)[: 71 * FS]
    for kind in ["stop", "restart", "speech", "silence", "backchannel"]:
        x = speech.copy()
        if kind == "stop":
            x[13 * FS :] = 0
        elif kind == "restart":
            x[13 * FS : 16 * FS] = 0
        elif kind == "silence":
            x[:] = 0
        elif kind == "backchannel":
            x[: 8 * FS] = 0
            x[14 * FS :] = 0
        ids = []
        suffix = []
        for arm, changed in [("joint", False), (mode, False), (mode, True)]:
            f.put(b, h)
            sample = x.copy()
            if changed:
                sample[39 * FS :] ^= np.int16(8192)
            frames = []
            for t in (0, 32):
                y, _ = render(b, bank, window(sample, t), t, arm)
                frames.append(y.frames)
            if arm == mode:
                ids.append(f.hasharr(frames[0]))
                suffix.append(f.hasharr(frames[1]))
            if not changed:
                edited = dict(
                    d,
                    offset=0,
                    cut=None,
                    block=0,
                    pause=None,
                    restart=37,
                    warnings=["edited"],
                )
                record(
                    edited, arm, np.concatenate(frames), [], panel="edited", edit=kind
                )
        assert ids[0] == ids[1] and suffix[0] != suffix[1]
        f.append(
            "prefix.jsonl", {"kind": kind, "cutoff": 39, "ids": ids, "suffix": suffix}
        )
        print("checked", kind)


def held_cases(rows):
    for i in range(2, 8):
        yield "stress", shifted(rows[i], 0)
    for i in (0, 1):
        for s in (0, 16):
            yield "seed", dict(shifted(rows[i], s), seed=13001 + i)
    for who in ("call03", "call04"):
        for s in (0, 16):
            yield "portrait", dict(shifted(rows[0], s), who=who, seed=12029)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["pilot", "light", "half", "firm", "hard", "bounded"])
    mode = p.parse_args().arm
    rows = cases()
    b = f.start()
    with f.sampler(b, 2):
        bank = QuietBank(b)
        init = setup(b, rows[0])
        size, ms = f.timed(bank.prepare, b, init)
        print("quiet bank", size, ms)
        pilot = mode == "pilot"
        if not pilot:
            verify_cache(b, bank, setup(b, rows[1]), pcm(shifted(rows[1], 4)))
        grid = (
            FAILURES + GUARDS if pilot else [(i, s) for i in [0, 1] for s in range(32)]
        )
        initial = {}
        for num, (i, s) in enumerate(grid):
            d = shifted(rows[i], s)
            if i not in initial:
                initial[i] = (setup(b, d), b.reference)
            h, b.reference = initial[i]
            b.seed = d["seed"]
            arms = ["hard", "light", "half", "firm"] if pilot else ["joint", mode]
            if num % 2:
                arms.reverse()
            run_case(
                b,
                bank,
                h,
                d,
                [mode] if mode == "bounded" else arms,
                "pilot" if pilot else "grid",
            )
        if not pilot:
            for num, (panel, d) in enumerate(held_cases(rows)):
                arms = ["joint", mode] if num % 2 == 0 else [mode, "joint"]
                run_case(
                    b,
                    bank,
                    setup(b, d),
                    d,
                    [mode] if mode == "bounded" else arms,
                    panel,
                )
            challenge(b, bank, mode, rows[0])
    f.write(
        "complete.json",
        {
            "policy": mode,
            "pairs": len(grid),
            "cache_bytes": size,
            "setup_ms": ms,
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
