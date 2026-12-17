"""Prospective negative or recovery check. No tuning on this seed."""

import fixed as f
import torch
from auto_fade import render
from auto_long import template
from phase1_control import setup, window
from phase1_fast import QuietBank
from phase1_pulse import make_masks, verify_fixed


@torch.inference_mode()
def main():
    seed = 170913
    who = "call02"
    x, meta = template()
    f.write(
        "protocol.json",
        {
            "seed": seed,
            "who": who,
            "mode": "joint",
            "audio": meta["audio"],
            "arm": "early",
            "release": False,
        },
    )
    b = f.start()
    with f.sampler(b, 2):
        h = setup(b, {"who": who, "seed": seed})
        bank = QuietBank(b)
        mask = make_masks(who, b.device)["mouth"].reshape(1, 1, 1, 12, 16)
        states = {"control": (h, h[5][0])}
        refs = {}
        first = None
        for i in range(260):
            if i % 20 == 0:
                print(i, f.check_temp(), flush=True)
            obs = window(x, 32 * i)
            for arm, (state, hist) in list(states.items()):
                f.put(b, state)
                # Until the first trigger, the same rendered frames feed both arms.
                branch = "early" if first is None else arm
                (rgb, new, y, alarm), ms = f.timed(
                    render, b, bank, obs, i, "joint", hist, mask, refs, branch, False
                )
                new_state = f.take(b)
                record = {
                    "i": i,
                    "arm": arm,
                    "alarm": alarm,
                    "luma": y.tolist(),
                    "ms": ms,
                    "sha": f.hasharr(rgb),
                }
                if i >= 200:
                    f.save(rgb)
                f.append("blocks.jsonl", record)
                if first is None and alarm:
                    first = i
                    states["early"] = (new_state, new)
                    new = new_state[5][0]
                    print("fork", first, flush=True)
                states[arm] = (new_state, new)
            if first is not None:
                verify_fixed(states["early"][0], states["control"][0])
    f.write(
        "complete.json",
        {
            "first": first,
            "control": 260,
            "extra": 259 - first if first is not None else 0,
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
