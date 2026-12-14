"""One complete frozen render per block and arm. Private matched controls."""

import argparse
import json
import random
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from auto_net import Repair, apply
from auto_pairs import observe
from inputs import cases
from phase1_control import setup, window
from phase1_fast import QuietBank, policy
from phase1_pulse import SEEDS, make_masks, verify_fixed
from phase1_select import SHIFTS
from phase1_sweep import pcm, record, shifted
from realtime.gpu import avatarforever as backend

CORRECT = ("full", "protect", "reverse")


def load(src, device):
    meta = json.loads((src / "complete.json").read_text())
    name = meta["chosen"]["variant"]
    path = src / (name + ".pt")
    assert f.sha(path) == meta["sha"]
    model = Repair(name).to(device)
    model.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["state"]
    )
    return model.eval(), meta["sha"]


@contextmanager
def separate(b, history):
    shown, audio = b.previous
    b.previous = history, audio
    decoder = backend.decode_video
    calls = []

    def decode(z, *args, **kwargs):
        calls.append(1)
        assert z.shape[2] == 8
        return decoder(torch.cat([shown, z[:, :, 4:]], dim=2), *args, **kwargs)

    with patch.object(backend, "decode_video", decode):
        yield
    assert len(calls) == 1


def route(b, bank, obs, t, arm, history, mask, enabled, model):
    a = f.feed(obs, t, 32)
    weights = policy(obs, "bounded")
    cue = (
        enabled
        and arm != "joint"
        and any(weights)
        and b.listening.preview(a).profile != "quiet"
    )
    repair = cue and arm in CORRECT
    with (
        separate(b, history),
        bank.install(weights) if cue else nullcontext(),
    ):
        if repair:
            frames, early = observe(b, a)
        else:
            frames = f.gen(b, a).frames
    latent = b.previous[0]
    rms = 0.0
    if repair:
        w = torch.tensor([weights], device=latent.device, dtype=torch.float32)
        delta = model(latent, history, early, w)
        latent = apply(
            latent,
            delta,
            mask if arm == "protect" else 0.0,
            -1.0 if arm == "reverse" else 1.0,
        )
        rms = float((latent.float() - b.previous[0].float()).square().mean().sqrt())
        assert np.isfinite(rms)
    return frames, latent, {"weights": weights if cue else (), "passes": 1, "rms": rms}


def archive():
    def read(folder, file):
        return map(json.loads, (f.ROOT.parent / folder / file).read_text().splitlines())

    old = {
        (r["pair"], r["i"], r["arm"]): r["digest"]
        for r in read("pulse", "pulses.jsonl")
    }
    for folder, arm in (("sweep", "joint"), ("bounded", "bounded")):
        for r in read(folder, "clips.jsonl"):
            if (
                r["method"] == arm
                and not r["stress"]
                and r.get("panel", "grid") == "grid"
            ):
                old[(r["key"], r["seed"], r["shift"], arm)] = r["digest"]
    return old


def replay(b, bank, row, h, x, old, arms, panel, model, fn=route):
    who = row["who"]
    mask = make_masks(who, b.device)["mouth"].reshape(1, 1, 1, 12, 16)
    pulse = panel == "pulse"
    key = (
        f"{who}-{row['seed']}"
        if pulse
        else f"{row['key']}-{who}-{row['seed']}-{row['shift']}"
    )
    count = 5 if pulse else (row["offset"] + row["restart"] + 26) // 32 + 1
    states = dict.fromkeys(arms, h)
    histories = dict.fromkeys(arms, h[5][0])
    frames = {a: [] for a in arms}
    times = {a: [] for a in arms}
    first = None
    for i in range(count):
        obs = window(x, i * 32)
        order = list(arms)
        random.Random(9037 + i + row.get("shift", 0) * 37 + row["seed"]).shuffle(order)
        for arm in order:
            f.put(b, states[arm])
            (rgb, latent, info), ms = f.timed(
                fn,
                b,
                bank,
                obs,
                i * 32,
                arm,
                histories[arm],
                mask,
                not pulse or i == 0,
                model,
            )
            histories[arm] = latent
            states[arm] = f.take(b)
            times[arm].append(ms)
            frames[arm].append(rgb)
            if info["weights"] and first is None:
                first = i
            if pulse:
                digest = f.save(rgb)
                if arm in ("joint", "bounded"):
                    assert digest == old[(key, i, arm)]
            else:
                digest = f.hasharr(rgb)
            f.append(
                "blocks.jsonl",
                dict(panel=panel, pair=key, i=i, arm=arm, ms=ms, digest=digest, **info),
            )
        for arm in arms[1:]:
            verify_fixed(states[arms[0]], states[arm])
            if arm in CORRECT and "bounded" in arms and (first is None or i <= first):
                assert np.array_equal(frames["bounded"][-1], frames[arm][-1])
    if not pulse:
        for arm in arms:
            y = np.concatenate(frames[arm])
            if arm in ("joint", "bounded") and panel in ("pilot", "grid"):
                crop = y[row["offset"] : row["offset"] + row["restart"] + 27]
                assert (
                    f.hasharr(crop) == old[(row["key"], row["seed"], row["shift"], arm)]
                ), (key, arm)
            record(row, arm, y, times[arm], panel=panel)
    print(panel, key, f.check_temp(), flush=True)


def panels(mode, rows):
    if mode in ("pilot", "pulse", "both"):
        if mode in ("pilot", "both"):
            for r in rows[:2]:
                for s in SHIFTS:
                    d = shifted(r, s)
                    yield "pilot", d, pcm(d)
        if mode in ("pulse", "both"):
            raw = np.fromfile(f.ASSETS / "drift.pcm", dtype="<i2", count=160 * f.FS)
            x = np.tile(raw, 2)[: 167 * f.FS]
            assert (
                f.hasharr(x)
                == json.loads((f.ROOT.parent / "pulse" / "protocol.json").read_text())[
                    "audio"
                ]
            )
            for r in rows[:2]:
                for seed in SEEDS:
                    yield "pulse", dict(r, seed=seed), x
    elif mode == "cross":
        # Original grid pairs call07/12029 and call02/12030. Fill missing cells.
        assert [r["seed"] for r in rows[:2]] == [12029, 12030]
        for i, r in enumerate(rows[:2]):
            for shift in range(32):
                d = dict(shifted(r, shift), seed=rows[1 - i]["seed"])
                yield mode, d, pcm(d)
    elif mode in ("grid", "stress", "seed"):
        for r in rows[2:] if mode == "stress" else rows[:2]:
            for s in range(0, 32, 1 if mode == "grid" else 8):
                d = shifted(r, s)
                if mode == "seed":
                    d = dict(d, seed=613927)
                yield mode, d, pcm(d)
    else:
        raise ValueError(mode)


@torch.inference_mode()
def study(modes, arms, model, sha, fn=route, bank_cls=QuietBank):
    rows = cases()
    old = archive()
    f.write(
        "protocol.json",
        {"arms": arms, "panels": modes, "sha": sha, "steps": 2, "release": False},
    )
    b = f.start()
    n = pulses = 0
    with f.sampler(b, 2):
        bank = bank_cls(b)
        last = None
        for mode in modes:
            for panel, d, x in panels(mode, rows):
                k = d["who"], d["seed"]
                if last != k:
                    h = setup(b, d)
                    last = k
                if not bank.cache:
                    bank.prepare(b, h)
                replay(b, bank, d, h, x, old, arms, panel, model, fn)
                if panel == "pulse":
                    pulses += 1
                else:
                    n += len(arms)
    f.write(
        "complete.json",
        {
            "clips": n,
            "pulses": pulses,
            "peak": torch.cuda.max_memory_allocated(),
            "release": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="a14fit")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("joint", "bounded", *CORRECT),
        default=["joint", "bounded", "full", "protect", "reverse"],
    )
    p.add_argument("--panels", nargs="+", default=["both"])
    a = p.parse_args()
    study(a.panels, a.arms, *load(f.ROOT.parent / a.model, "cuda"))
