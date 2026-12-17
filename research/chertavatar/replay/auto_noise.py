"""Counterfactual 2^4 RNG study. Event boundaries are oracle labels for diagnosis."""

import json
from itertools import product

import fixed as f
import numpy as np
import torch
from inputs import cases
from phase1_control import setup, window
from phase1_fast import QuietBank, render
from phase1_pulse import verify_fixed
from phase1_sweep import pcm, record, shifted

SEEDS = (12029, 12030)
SHIFTS = tuple(range(0, 32, 2))


def uniform():
    result = {}
    for job, panel in [("a14env", "grid"), ("a14cross", "cross")]:
        file = f.ROOT.parent / job / "clips.jsonl"
        for r in map(json.loads, file.read_text().splitlines()):
            if r["method"] == "bounded" and r["panel"] == panel:
                k = (r["portrait"], r["seed"], r["shift"])
                assert k not in result
                result[k] = r["digest"]
    assert len(result) == 128
    return result


def path_states(b, bank, h, d):
    # RNG advancement is shape dependent. Verify it after every real block.
    x = pcm(d)
    f.put(b, h)
    noise = [b.generator.get_state().clone()]
    for t in range(0, 160, 32):
        render(b, bank, window(x, t), t, "bounded")
        noise.append(b.generator.get_state().clone())
    return noise


def run(b, bank, d, starts, noise, prior):
    x = pcm(d)
    end = (d["offset"] + d["restart"] + 26) // 32 + 1
    at = d["block"] // 32
    assert 2 <= at < end <= 5
    checked = count = 0
    for warm in (0, 1):
        cache = {}
        states = {}
        for lead, prev, restart in product((0, 1), repeat=3):
            which = (warm, lead, prev, restart)
            digits = "".join(map(str, which))
            order = [lead] * (at - 1) + [prev] + [restart] * (end - at)
            assert len(order) == end
            frames = []
            h = starts[warm]
            for i, bit in enumerate(order):
                key = tuple(order[: i + 1])
                if key not in cache:
                    f.put(b, h)
                    b.generator.set_state(noise[bit][i])
                    obs = window(x, i * 32)
                    (y, w), ms = f.timed(render, b, bank, obs, i * 32, "bounded")
                    state = f.take(b)
                    assert torch.equal(state[2], noise[bit][i + 1])
                    # Verify audio/sink/listening state after normalizing the RNG field.
                    if i in states:
                        verify_fixed(states[i], state[:2] + (states[i][2],) + state[3:])
                    else:
                        states[i] = state
                    cache[key] = (y.frames, state)
                    count += 1
                    f.append(
                        "branches.jsonl",
                        {
                            "who": d["who"],
                            "shift": d["shift"],
                            "warm": warm,
                            "prefix": key,
                            "ms": ms,
                            "cue": w,
                            "digest": f.hasharr(y.frames),
                        },
                    )
                rgb, h = cache[key]
                frames.append(rgb)
            y = np.concatenate(frames)
            row = dict(d, seed=SEEDS[warm])
            if len(set(which)) == 1:
                crop = y[row["offset"] : row["offset"] + row["restart"] + 27]
                assert f.hasharr(crop) == prior[(row["who"], row["seed"], row["shift"])]
                checked += 1
            record(row, "mix" + digits, y, [], panel="noise", bits=which)
        del cache
    assert checked == 2
    print(
        d["who"],
        d["shift"],
        "verified",
        checked,
        "branches",
        count,
        f.check_temp(),
        flush=True,
    )
    return count


@torch.inference_mode()
def main():
    rows = cases()
    prior = uniform()
    f.write(
        "protocol.json",
        {
            "seeds": SEEDS,
            "shifts": SHIFTS,
            "fields": ["warm", "lead", "previous", "restart_onward"],
            "oracle": True,
            "release": False,
        },
    )
    b = f.start()
    n = 0
    with f.sampler(b, 2):
        bank = QuietBank(b)
        for row in rows[:2]:
            starts = [setup(b, dict(row, seed=s)) for s in SEEDS]
            if not bank.cache:
                bank.prepare(b, starts[0])
            noise = [path_states(b, bank, h, shifted(row, 31)) for h in starts]
            for shift in SHIFTS:
                n += run(b, bank, shifted(row, shift), starts, noise, prior)
    f.write(
        "complete.json",
        {
            "clips": 32 * len(SHIFTS),
            "checked": 4 * len(SHIFTS),
            "branches": n,
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
