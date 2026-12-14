"""Offline two-pass history intervention. Never replace displayed decoder history."""

import json
from unittest.mock import patch

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_control import setup, window
from phase1_fast import QuietBank, policy
from phase1_pulse import SEEDS, make_masks, verify_fixed
from phase1_sweep import pcm, record, shifted
from realtime.gpu import avatarforever as backend

ARMS = ("joint", "bounded", "restore", "selective", "uniform")
SHIFTS = (0, 6, 16, 24)


def mix(clean, displayed, mask, arm):
    """Keep the proposed mix in native precision. Match the norm after rounding."""
    assert clean.shape == displayed.shape and clean.shape[-2:] == (12, 16)
    if arm == "restore":
        return clean, 0.0, 0.0
    if arm not in ("selective", "uniform"):
        raise ValueError(arm)
    base = clean.float()
    diff = displayed.float() - base
    selected = (base + diff * mask.reshape(1, 1, 1, 12, 16)).to(clean.dtype)
    scale = (selected.float() - base).norm()
    ratio = (scale / diff.norm().clamp_min(1e-12)).item()
    if arm == "selective" or scale.item() == 0:
        return selected, ratio, 0.0
    # Monotone BF16 rounding, so bisection can match the realized perturbation.
    lo, hi = 0.0, 1.0
    best, err = None, float("inf")
    for _ in range(14):
        alpha = (lo + hi) / 2
        trial = (base + alpha * diff).to(clean.dtype)
        error = ((trial.float() - base).norm() / scale).item() - 1
        if abs(error) < err:
            best, err = trial, abs(error)
        if error < 0:
            lo = alpha
        else:
            hi = alpha
    if err > 0.02:
        # A single BF16 rounding threshold can flip many equal-magnitude terms.
        # Split only those tied entries between the two adjacent rounded tensors.
        lower = (base + lo * diff).to(clean.dtype)
        upper = (base + hi * diff).to(clean.dtype)
        delta = (upper.float() - base).square() - (lower.float() - base).square()
        assert delta.min() >= 0
        budget = scale.square() - (lower.float() - base).square().sum()
        cumulative = delta.flatten().cumsum(0).reshape_as(delta)
        candidate = torch.where(cumulative - delta * 0.5 <= budget, upper, lower)
        residual = abs(((candidate.float() - base).norm() / scale).item() - 1)
        if residual < err:
            best, err = candidate, residual
    if err > 0.02:
        raise ValueError(f"Norm mismatch {err}")
    return best, ratio, err


def route(b, bank, obs, t, arm, history, mask, enabled):
    """Enter with display state. Return next generator history separately."""
    a = f.feed(obs, t, 32)
    weights = policy(obs, "bounded")
    cue = (
        enabled
        and arm != "joint"
        and any(weights)
        and b.listening.preview(a).profile != "quiet"
    )
    dual = cue and arm not in ("bounded", "joint")
    shown, audio = b.previous
    b.previous = (history, audio)
    if dual:
        before = f.take(b)
        f.gen(b, a)
        control = f.take(b)
        f.put(b, before)
    decode = backend.decode_video
    calls = []

    def actual(z, *args, **kwargs):
        calls.append(1)
        assert torch.equal(z[:, :, :4], history)
        return decode(torch.cat([shown, z[:, :, 4:]], dim=2), *args, **kwargs)

    with patch.object(backend, "decode_video", actual):
        if cue:
            with bank.install(weights):
                out = f.gen(b, a)
        else:
            out = f.gen(b, a)
    assert len(calls) == 1
    latent = b.previous[0]
    ratio = err = None
    if dual:
        verify_fixed(control, f.take(b))
        latent, ratio, err = mix(control[5][0], latent, mask, arm)
    return (
        out.frames,
        latent,
        {
            "weights": weights if cue else (),
            "passes": 1 + int(dual),
            "ratio": ratio,
            "norm_error": err,
        },
    )


def replay(b, bank, row, h, x, archive, pulse):
    who = row["who"]
    mask = make_masks(who, b.device)["mouth"]
    key = f"{who}-{row['seed']}" if pulse else f"{who}-{row['shift']}"
    steps = 5 if pulse else (row["offset"] + row["restart"] + 26) // 32 + 1
    states = dict.fromkeys(ARMS, h)
    histories = dict.fromkeys(ARMS, h[5][0])
    rgb = {a: [] for a in ARMS}
    times = {a: [] for a in ARMS}
    first = None
    for i in range(steps):
        t = i * 32
        obs = window(x, t)
        arms = ARMS[i % len(ARMS) :] + ARMS[: i % len(ARMS)]
        for arm in arms:
            f.put(b, states[arm])
            (frames, hist, info), ms = f.timed(
                route, b, bank, obs, t, arm, histories[arm], mask, not pulse or i == 0
            )
            states[arm] = f.take(b)
            histories[arm] = hist
            rgb[arm].append(frames)
            times[arm].append(ms)
            if info["weights"] and first is None:
                first = i
            if pulse:
                assert bool(info["weights"]) == (i == 0 and arm != "joint")
                digest = f.save(frames)
                if arm in ("joint", "bounded"):
                    assert digest == archive[(key, i, arm)]
            else:
                digest = f.hasharr(frames)
            f.append(
                "blocks.jsonl",
                {
                    "pair": key,
                    "panel": "pulse" if pulse else "restart",
                    "i": i,
                    "arm": arm,
                    "ms": ms,
                    "digest": digest,
                    **info,
                },
            )
        for arm in ARMS[1:]:
            verify_fixed(states["joint"], states[arm])
            if first is None or i <= first:
                assert np.array_equal(rgb[arm][-1], rgb["bounded"][-1])
        assert torch.equal(histories["restore"], histories["joint"])
        if pulse and i >= 2:
            assert np.array_equal(rgb["restore"][-1], rgb["joint"][-1])
    assert first is not None
    if not pulse:
        for arm in ARMS:
            full = np.concatenate(rgb[arm])
            if arm in ("joint", "bounded"):
                crop = full[row["offset"] : row["offset"] + row["restart"] + 27]
                assert f.hasharr(crop) == archive[(key, arm)]
            record(row, arm, full, times[arm], panel="select")
    print("pulse" if pulse else "restart", key, f.check_temp())


def main(*, restart_only=False):
    src = f.ROOT.parent / "pulse"

    def read(name):
        return map(json.loads, (src / name).read_text().splitlines())

    reference = {
        (r["pair"], r["i"], r["arm"]): r["digest"] for r in read("pulses.jsonl")
    }
    prior = {
        (r["portrait"] + "-" + str(r["shift"]), r["method"]): r["digest"]
        for r in read("clips.jsonl")
    }
    assert len(reference) == 120 and len(prior) == 32
    raw = np.fromfile(f.ASSETS / "drift.pcm", dtype="<i2", count=160 * f.FS)
    x = np.tile(raw, 2)[: 167 * f.FS]
    assert f.hasharr(x) == json.loads((src / "protocol.json").read_text())["audio"]
    f.write(
        "protocol.json",
        {
            "seeds": SEEDS,
            "arms": ARMS,
            "audio": f.hasharr(x),
            "steps": 2,
            "shifts": SHIFTS,
            "release": False,
        },
    )
    b = f.start()
    with f.sampler(b, 2):
        bank = QuietBank(b)
        if restart_only:
            # Private recovery path. A restart-only job cannot stand alone as a study.
            bank.prepare(b, setup(b, dict(cases()[0], seed=SEEDS[0])))
        for row in [] if restart_only else cases()[:2]:
            for seed in SEEDS:
                d = dict(row, seed=seed)
                h = setup(b, d)
                if not bank.cache:
                    bank.prepare(b, h)
                replay(b, bank, d, h, x, reference, True)
        for row in cases()[:2]:
            h = setup(b, row)
            for shift in SHIFTS:
                d = shifted(row, shift)
                replay(b, bank, d, h, pcm(d), prior, False)
    f.write(
        "complete.json",
        {"clips": 40, "pairs": 0 if restart_only else 6, "release": False},
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
