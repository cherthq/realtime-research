"""Single-render ablations on the existing fixed prompt bank, no fitted parameters."""

import argparse
from contextlib import nullcontext

import fixed as f
from auto_envelope import RULES, envelope
from auto_trial import study
from phase1_fast import policy


def scale(arm, layer, step, unit):
    if arm in ("joint", "bounded", *RULES):
        return 1.0
    if arm == "coarse":
        return float(step == 0)
    if arm == "refine":
        return float(step == 1)
    if arm == "front":
        return float(layer < 24)
    if arm == "back":
        return float(layer >= 24)
    if arm == "audio":
        return float(unit == 8)
    raise ValueError(arm)


def route(b, bank, obs, t, arm, history, mask, enabled, model):
    a = f.feed(obs, t, 32)
    weights = policy(obs, "bounded")
    if arm in RULES:
        weights = envelope(obs, b.audio_left, f.FS, arm, weights)
    cue = (
        enabled
        and arm != "joint"
        and any(weights)
        and b.listening.preview(a).profile != "quiet"
    )

    def gain(layer, step, unit):
        return scale(arm, layer, step, unit)

    with bank.install(weights, scale=gain) if cue else nullcontext():
        frames = f.gen(b, a).frames
    return frames, b.previous[0], {"weights": weights if cue else (), "passes": 1}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--arms",
        nargs="+",
        default=["joint", "bounded", "coarse", "refine", "front", "back", "audio"],
    )
    p.add_argument("--panels", nargs="+", default=["both"])
    a = p.parse_args()
    study(a.panels, a.arms, None, None, route)
