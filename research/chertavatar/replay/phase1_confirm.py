"""Fill the other 28 phases per portrait for the preselected middle group."""

import fixed as f
import numpy as np
import torch
from fixed import FS
from inputs import cases
from phase1_control import (
    challenge,
    decisions,
    detector,
    quiet_context,
    setup,
    step,
    window,
)
from phase1_sweep import pcm, record, shifted


@torch.inference_mode()
def main():
    net, path = detector()
    b = f.start()
    rows = cases()
    with f.sampler(b, 2):
        ctx = quiet_context(b, setup(b, rows[0]))
        added = 0
        for d0 in rows[:2]:
            h = setup(b, d0)
            for shift in range(32):
                if shift % 8 == 0:
                    continue
                d = shifted(d0, shift)
                f.put(b, h)
                x = pcm(d)
                history = np.pad(x, (7 * FS, 0))
                frames = []
                times = []
                actions = []
                for t in range(0, d["offset"] + d["restart"] + 27, 32):
                    inp = f.feed(window(x, t), t, 32)
                    act = decisions(window(history, t), net)["middle"]
                    actions.append((b.listening.preview(inp).profile, act))
                    y, ms = f.timed(step, b, inp, "middle", act, d["who"], ctx)
                    frames.append(y.frames)
                    times.append(ms)
                record(
                    d,
                    "middle",
                    np.concatenate(frames),
                    times,
                    panel="confirm",
                    actions=actions,
                )
                added += 1
                print(d["who"], shift, f.check_temp() if shift % 8 == 1 else "")
        challenge(b, net, ctx, "middle")
    f.write(
        "complete.json",
        {
            "added": added,
            "edited": 5,
            "policy": "middle",
            "cue_sha": f.sha(path),
            "release": False,
        },
    )


if __name__ == "__main__":
    main()
