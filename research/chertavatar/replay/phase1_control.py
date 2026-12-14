"""Offline two-step interventions. The policy receives PCM only, never event labels."""

import random
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import history
import numpy as np
import torch
from cuepilot import features, network
from fixed import FS
from inputs import cases
from phase1_sweep import pcm, record, shifted

# Fixed from the source portrait landmarks, in 12x16 latent grid units.
FACES = {
    "call02": (6.5, 7.3),
    "call07": (7.5, 6.5),
    "call03": (8.5, 7.7),
    "call04": (6.6, 5.1),
}
GROUPS = {"early": range(16), "middle": range(16, 32), "late": range(32, 48)}
ARMS = [
    "joint",
    "volume",
    "classifier",
    "tail",
    "hard",
    "blend",
    "local",
    "ramp",
    "video",
    "learned",
    "wrong",
    "face",
    *GROUPS,
]


def quiet_context(b, h):
    # Capture the transformed prompt with the same projection used by the renderer.
    result = {}

    class Done(Exception):
        pass

    def intercept(video, audio, *args, **kwargs):
        result.update(video=video.context.clone(), audio=audio.context.clone())
        raise Done

    f.put(b, h)
    dummy = f.feed(np.zeros(39 * FS, "<i2"), 0, 32)
    quiet = replace(b.listening.preview(dummy), profile="quiet")
    try:
        with (
            patch.object(
                b.modules.transformer.velocity_model, history.PROCESS, intercept
            ),
            patch.object(b.listening, "preview", lambda _: quiet),
        ):
            f.gen(b, dummy)
    except Done:
        pass
    finally:
        f.put(b, h)
    assert len(result) == 2
    return result


def decisions(audio, net):
    # 7 past ticks, 32 current. The seven lookahead ticks go only to the renderer.
    assert audio.size == 39 * FS
    raw = np.pad(audio, (0, 9 * FS))
    z = torch.cat([features(raw[i * FS : (i + 32) * FS], 0)[0][7:23] for i in (0, 16)])
    prob = (net(z)[:, 0] > 0).numpy()
    db = 10 * np.log10(
        np.mean((audio[7 * FS :].reshape(32, FS) / 32768.0) ** 2, 1).clip(1e-10)
    )
    active = db > -46
    quiet = ~active.reshape(4, 8).any(1)
    pred = ~prob.reshape(4, 8).any(1)
    last = (3,) if quiet[3] else ()
    indices = tuple(map(int, np.flatnonzero(quiet)))
    return dict(
        joint=(),
        volume="whole" if quiet.all() else (),
        classifier="whole" if pred.all() else (),
        tail="whole" if last else (),
        hard=last,
        blend=last,
        local=indices,
        ramp=indices,
        video=indices,
        learned=tuple(map(int, np.flatnonzero(pred))),
        wrong=(0,) if last else (),
        zero=indices,
        face=indices,
        **{k: indices for k in GROUPS},
    )


@contextmanager
def route(b, ctx, arm, cells, who):
    """Direct changes to text attention are restricted to selected current tokens."""
    model = b.modules.transformer.velocity_model
    saved = []
    hits = []
    unit = 192
    vid = torch.ones(unit, device=b.device)
    if arm == "face":
        x, y = FACES[who]
        pos = torch.arange(unit, device=b.device)
        vid = (
            ((pos % 16 + 0.5 - x) ** 2 + (pos // 16 + 0.5 - y) ** 2) <= 2.25**2
        ).float()
    vmask = torch.zeros(4, unit, device=b.device)
    amask = torch.zeros(4, 8, device=b.device)
    for i in cells:
        weight = min(1.0, 0.5 * (1 + int(i - 1 in cells))) if arm == "ramp" else 1.0
        vmask[i] = vid * weight
        amask[i] = weight
    strength = {"blend": 0.5, "zero": 0.0}.get(arm, 1.0)
    masks = [(m * strength).reshape(1, -1, 1).bfloat16() for m in (vmask, amask)]

    def wrap(layer, fn):
        def run(x, context, attn, *args, **kw):
            assert attn is layer.attn2 or attn is layer.audio_attn2
            audio = attn is layer.audio_attn2
            mask = masks[int(audio)]
            n = mask.shape[1]
            assert x.shape[1] in (n, 3 * n)
            y = fn(x, context, attn, *args, **kw)
            hits.append(1)
            if audio and arm in ("face", "video"):
                return y
            other = ctx["audio" if audio else "video"]
            assert other.shape == context.shape
            alt = fn(x, other, attn, *args, **kw)
            part = torch.lerp(y[:, -n:], alt[:, -n:], mask.to(y.dtype))
            return torch.cat([y[:, :-n], part], 1)

        return run

    try:
        for i in GROUPS.get(arm, range(48)):
            layer = model.transformer_blocks[i]
            old = layer._apply_text_cross_attention
            saved.append((layer, old))
            layer._apply_text_cross_attention = wrap(layer, old)
        yield
        assert len(hits) == 4 * len(saved)
    finally:
        for layer, fn in saved:
            layer._apply_text_cross_attention = fn


def step(b, inp, arm, action, who, ctx):
    cue = b.listening.preview(inp)
    if action == "whole":
        with patch.object(
            b.listening, "preview", lambda _: replace(cue, profile="quiet")
        ):
            return f.gen(b, inp)
    if action and (cue.profile != "quiet" or arm == "zero"):
        with route(b, ctx, arm, action, who):
            return f.gen(b, inp)
    return f.gen(b, inp)


def window(x, t):
    return x[t * FS : (t + 39) * FS]


def setup(b, d):
    path = f.REPO / "realtime/demo-avatars" / (d["who"] + ".png")
    with patch.object(f, "portrait", lambda name: path):
        return f.fresh(b, d["who"], d["seed"])


def test_case(b, d, net, ctx, num, panel):
    h = setup(b, d)
    x = pcm(d)
    padded = np.pad(x, (7 * FS, 0))
    end = ((d["restart"] + d["offset"] + 26) // 32 + 1) * 32
    ticks = range(0, end, 32)
    actions = {t: decisions(window(padded, t), net) for t in ticks}
    arms = ARMS.copy()
    if num in (0, 1, 4):
        arms.append("zero")
    random.Random(2122 + num).shuffle(arms)
    # Reuse only an identical initial block sequence, with full state and RNG restored.
    cache = {}
    results = {}
    states = set()
    for arm in arms:
        f.put(b, h)
        clips = []
        times = []
        chain = ()
        log = []
        for t in ticks:
            a = f.feed(window(x, t), t, 32)
            profile = b.listening.preview(a).profile
            act = actions[t][arm]
            log.append((profile, act))
            label = (
                ()
                if not act or (profile == "quiet" and arm != "zero")
                else ("whole",)
                if act == "whole"
                else (arm, act)
            )
            chain += (label,)
            if chain in cache:
                st, rgb = cache[chain]
                f.put(b, st)
                times.append(None)
            else:
                y, ms = f.timed(step, b, a, arm, act, d["who"], ctx)
                rgb = y.frames
                cache[chain] = (f.take(b), rgb)
                times.append(ms)
            clips.append(rgb)
        states.add(f.hasharr(b.generator.get_state()))
        full = np.concatenate(clips)
        results[arm] = f.hasharr(full)
        record(d, arm, full, times, actions=log, panel=panel)
    assert len(states) == 1
    if "zero" in results:
        assert results["joint"] == results["zero"]
    print(num, panel, d["who"], d["shift"], len(cache), f.check_temp())


def challenge(b, net, ctx, policy="local"):
    # A timed edit of real PCM tests causality, not linguistic adequacy.
    import realtime.gpu.avatarforever as worker

    d = shifted(cases()[0], 0)
    h = setup(b, d)
    audio = pcm(d)[(d["offset"] + 38) * FS : (d["offset"] + 55) * FS]
    speech = np.tile(audio, 5)[: 71 * FS]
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
        for stride in (16, 32):
            end = (stride + 7) * FS
            alternative = x.copy()
            alternative[end:] = np.bitwise_xor(x[end:], np.int16(8192))
            assert np.all(x[end:] != alternative[end:])
            ids = []
            suffix = []
            for sample in (x, alternative):
                f.put(b, h)
                observed = sample[:end].copy()
                a = f.feed(observed, 0, stride)
                choices = decisions(
                    np.pad(observed[: stride * FS], (7 * FS, (32 - stride) * FS)), net
                )
                cells = tuple(i for i in choices[policy] if i * 8 < stride)
                if stride == 32:
                    y = step(b, a, policy, cells, d["who"], ctx)
                    front = y.frames
                    back = f.gen(b, f.feed(sample[32 * FS :], 32, 32)).frames
                else:
                    profile = b.listening.preview(a).profile
                    tmp = worker.ARFeatureCache()
                    kv = {}
                    left = []
                    with route(b, ctx, policy, cells, d["who"]):
                        front = history.prefix(
                            b,
                            h,
                            replace(a, valid_samples=32 * FS),
                            kv,
                            left,
                            profile,
                            tmp,
                        )
                    back = history.suffix(
                        b, h, f.feed(sample[: 39 * FS], 0, 32), tmp, kv, left, profile
                    )
                    assert not kv
                ids.append(f.hasharr(front))
                suffix.append(f.hasharr(back))
            assert ids[0] == ids[1]
            f.append(
                "prefix.jsonl",
                {
                    "kind": kind,
                    "stride": stride,
                    "cutoff": stride + 7,
                    "ids": ids,
                    "suffix_changed": suffix[0] != suffix[1],
                },
            )
        for arm in (
            ["joint", "local", "ramp", "face"] if policy == "local" else [policy]
        ):
            f.put(b, h)
            clips = []
            for t in (0, 32):
                inp = f.feed(window(x, t), t, 32)
                act = decisions(window(np.pad(x, (7 * FS, 0)), t), net)[arm]
                clips.append(step(b, inp, arm, act, d["who"], ctx).frames)
            synthetic = dict(
                d, offset=0, restart=37, cut=36, pause=[0.8, 1.48], warnings=["edited"]
            )
            record(synthetic, arm, np.concatenate(clips), [], panel="edited", edit=kind)
        print("challenge", kind, f.check_temp())


@torch.inference_mode()
def detector():
    path = f.ROOT.parent / "cue" / "cue0.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["look"] == 0
    net = network(0)
    net.load_state_dict(data["state"])
    net.eval()
    return net, path


@torch.inference_mode()
def main():
    net, path = detector()
    rows = cases()
    b = f.start()
    with f.sampler(b, 2):
        ctx = quiet_context(b, setup(b, rows[0]))
        configs = [
            (shifted(rows[i], s), "core") for s in (0, 8, 16, 24) for i in (0, 1)
        ]
        configs += [(shifted(rows[i], 0), "stress") for i in range(2, 8)]
        configs += [
            (dict(shifted(rows[i], s), seed=13001 + i), "seed")
            for i in (0, 1)
            for s in (0, 16)
        ]
        configs += [
            (dict(shifted(rows[0], s), who=w, seed=12029), "portrait")
            for w in ("call03", "call04")
            for s in (0, 16)
        ]
        f.write(
            "design.json",
            {
                "cue_sha": f.sha(path),
                "portraits": {
                    k: f.sha(f.REPO / "realtime/demo-avatars" / (k + ".png"))
                    for k in FACES
                },
                "arms": ARMS,
            },
        )
        for num, (d, panel) in enumerate(configs):
            test_case(b, d, net, ctx, num, panel)
            if num == 1:
                challenge(b, net, ctx)
    f.write("complete.json", {"pairs": len(configs), "release": False})


if __name__ == "__main__":
    main()
