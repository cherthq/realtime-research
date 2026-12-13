"""Compare joint and split history paths with and without current-token cues."""

import random
import time
from contextlib import contextmanager
from dataclasses import replace

import fixed as f
import history
import numpy as np
import realtime.gpu.avatarforever as worker
import torch
from cuepilot import features
from fixed import FS
from inputs import ASSETS
from inputs import cases as load_cases
from pilot import netload, project


def channels(x, t, net, look, side):
    # Only allowed arrival through t + 23 or t + 39. Prepend seven true past ticks.
    start = t + 16 * side
    raw = x[(start - 7) * FS : (start + 23) * FS]
    assert len(raw) == 30 * FS
    z, _ = features(np.pad(raw, (0, 2 * FS)), look)
    return (net(z[7:23])[:, 0] > 0).int().tolist()


def residual(prob, prev):
    feat = []
    for i in [0, 8]:
        s = prob[i : i + 8]
        pairs = list(zip(([prev] if i == 0 else [prob[i - 1]]) + s[:-1], s))
        feat.append([sum(s) / 8, int((0, 1) in pairs), int((1, 0) in pairs)])
    return torch.tensor(feat, dtype=torch.float32).repeat_interleave(192, dim=0)[None]


@contextmanager
def intervention(body, proj, prob, prev, side):
    # Inject into only this half's current tokens. No update to persistent or sink tokens.
    extra = proj(residual(prob, prev).to("cuda"))
    hits = []

    def hook(mod, args, y):
        assert y.shape[1] in (2304, 768), y.shape
        start = y.shape[1] - 768 + side * 384
        out = y.clone()
        out[:, start : start + 384] += extra.to(y.dtype)
        hits.append(tuple(y.shape))
        return out

    hand = body.patchify_proj.register_forward_hook(hook)
    try:
        yield
    finally:
        hand.remove()
    assert hits, hits


def active(b, x, t, proj, net, look, mode):
    from contextlib import nullcontext

    h = f.take(b)
    limited = replace(f.feed(x[t * FS : (t + 23) * FS], t, 16), valid_samples=32 * FS)
    profile = b.listening.preview(f.feed(x[t * FS : (t + 23) * FS], t, 16)).profile
    keys = {}
    left = []
    tmp = worker.ARFeatureCache()
    prob = []
    prev = 0
    for side in [0, 1]:
        if mode != "plain":
            p = channels(x, t, net, look, side)
            if mode == "flip":
                p = [1 - z for z in p]
            if not side:
                # Last label for the boundary can use the past only.
                k = x[(t - 8) * FS : t * FS]
                prev = (
                    int(net(features(np.pad(k, (0, 24 * FS)), 0)[0][7])[0] > 0)
                    if look == 0
                    else p[0]
                )
                if mode == "flip":
                    prev = 1 - prev
            prob += p
            ctx = intervention(
                b.modules.transformer.velocity_model, proj, p, prev, side
            )
            prev = p[-1]
        else:
            ctx = nullcontext()
        with ctx:
            if side == 0:
                a = history.prefix(b, h, limited, keys, left, profile, tmp)
            else:
                full = f.feed(x[t * FS : (t + 39) * FS], t, 32)
                c = history.suffix(b, h, full, tmp, keys, left, profile)
    assert not keys
    return np.concatenate([a, c]), prob


def motion(b, info, items, labels, nets):
    bank = project(b, items)
    proj = bank.state
    cases = load_cases()
    for num, d in enumerate(cases):
        x = np.pad(
            np.fromfile(
                (ASSETS / "continuous") / d["source"] / "recorded.pcm", dtype="<i2"
            ),
            (FS * d["offset"], 64 * FS),
        )

        def full(t, x=x):
            return f.feed(x[t * FS : (t + 39) * FS], t, 32)

        f.fresh(b, d["who"], d["seed"])
        before = [f.gen(b, full(t)).frames for t in [0, 32]]
        h = f.take(b)
        results = {}
        arms = ["joint", "strict", "temporary", "cue0", "cue7", "flip"]
        random.Random(901 + num).shuffle(arms)
        for method in arms:
            f.put(b, h)
            trace = []
            frames = before.copy()
            preds = []
            for t in (64, 96):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                if method == "joint":
                    y = f.gen(b, full(t)).frames
                elif method == "strict":
                    profile = b.listening.preview(
                        f.feed(x[t * FS : (t + 23) * FS], t, 16)
                    ).profile
                    y = history.render(b, f.take(b), x, t, profile, strict=True)
                else:
                    lookup = 7 if method == "cue7" else 0
                    mode = "plain" if method == "temporary" else method
                    if t == 96 and method in ("cue0", "cue7", "temporary"):
                        saved = f.take(b)
                        swap = x.copy()
                        swap[(t + 23) * FS :] = 0
                        alt, _ = active(b, swap, t, proj, nets[lookup], lookup, mode)
                        f.put(b, saved)
                        torch.cuda.synchronize()
                        ts = time.perf_counter()
                    y, p = active(b, x, t, proj, nets[lookup], lookup, mode)
                    preds.extend(p)
                    if t == 96 and method in ("cue0", "cue7", "temporary"):
                        assert np.array_equal(y[:16], alt[:16])
                torch.cuda.synchronize()
                trace.append(1000 * (time.perf_counter() - ts))
                frames.append(y)
                assert b.position == (89 + t + 32) * FS
            for t in [128, 160, 192]:
                frames.append(f.gen(b, full(t)).frames)
            z = np.concatenate(frames)[d["offset"] : d["offset"] + 152]
            if method == "joint":
                assert f.hasharr(z) == d["expected"]["rgb"]
            assert f.hasharr(b.generator.get_state()) == d["expected"]["noise"]
            results[method] = {"rgb": f.save(z), "ms": trace, "pred": preds}
        f.append("human.jsonl", dict(d, results=results))
        print("C", num, f.check_temp())
    f.write(
        "complete.json",
        {"cases": len(cases), "prefix_checks": len(cases) * 3, "release": False},
    )


if __name__ == "__main__":
    with torch.inference_mode():
        inputs = netload()
        renderer = f.start()
        with f.sampler(renderer, 2):
            motion(renderer, *inputs)
