"""Verify the exposure control and actual suffix repair together.

Use the original sampled trajectory on purpose. A healthy rollout may
rarely trigger an edit at exactly the time of an interruption. A frozen
failure checkpoint exercises the correction as well as the rewind.
"""

import argparse
import time

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase4.deferred import install

from .baseline import engine, pose, solver
from .boundary import restore
from .exposure import RULES, Guard
from .probe import observe, order, reference
from .rewind import measure
from .trigger import Archive, HOLDS, Timed


def bind(renderer, anchor, name, report):
    run = renderer.render
    timed = name in HOLDS
    guard = Timed(anchor, name) if timed else Guard(anchor, name)
    if timed:
        timers = Archive()
        timers.remember(renderer.cursor, guard.remaining)

    def guarded(*args, **kwargs):
        current = renderer.cursor
        side = int(bool(len(current.pcm)))
        guard.reset(order(current.state[5][0]))
        if timed:
            guard.remaining = timers.at(current)
        with observe(True, guard, packet=side):
            y = run(*args, **kwargs)
        counter = 0
        if timed:
            timers.remember(renderer.cursor, guard.remaining)
            counter = int(guard.remaining.item())
        report.append((side, guard.info()["actions"], counter))
        return y

    renderer.render = guarded


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=sorted((set(RULES) | set(HOLDS)) - {"plain"}))
    p.add_argument("--source", default="longraw4")
    p.add_argument("--host-cues", choices=("cold", "warm"))
    p.add_argument("--cool", type=float, default=1)
    a = p.parse_args()
    src = f.ROOT.parent / a.source
    cfg, x, rows = reference(src)
    if cfg["mode"] != "fast":
        raise ValueError("Need split histories")
    blocks = (56, 106, 107, 108, 1111, 1147, 1192, 1201)
    b = f.start()
    edited = 0
    hits = 0
    deadlines = 0
    with torch.inference_mode(), solver(b, 4):
        pose(b, "call02", cfg["seed"])
        g = engine(b, preflight=True, resident=not a.host_cues, host_cues=a.host_cues)
        install(g)
        initial, _, _ = pose(b, cfg["portrait"], cfg["seed"])
        anchor = order(initial[5][0])
        before = thermal.sample()
        for k, i in enumerate(blocks):
            state = restore(src, i, initial[4], rows[i])
            t = 32 * i
            lead = x[f.FS * t : f.FS * (t + 23)].copy()
            speech = x[f.FS * (t + 16) : f.FS * (t + 39)].copy()
            quiet = np.zeros_like(speech)
            if not np.any(speech[: 16 * f.FS]):
                start = int(np.argmax(abs(x.astype(float)) > 1600))
                speech = x[start : start + 23 * f.FS].copy()
            for j, (good, bad) in enumerate(((quiet, speech), (speech, quiet))):
                changes = []

                def wrap(r, values=changes):
                    bind(r, anchor, a.policy, values)

                event = measure(
                    b,
                    state,
                    g,
                    lead,
                    good,
                    bad,
                    1 + (2 * k + j) % 4,
                    (j + k) % 2 == 0,
                    wrap=wrap,
                )
                # First two invocations produce the fresh eager reference.
                # They must match the final re-issued prefix and replacement.
                if [q[0] for q in changes[:2]] != [0, 1] or changes[:2] != changes[-2:]:
                    raise ValueError("Controller state did not rewind")
                count = sum(v for _, v, _ in changes[:2])
                edited += int(count > 0)
                hits += int(changes[1][1] > 0)
                deadlines += int(max(event["front"], event["repair"]) > 640)
                f.append(
                    "cuts.jsonl",
                    dict(
                        i=i,
                        actions=count,
                        suffix_actions=changes[1][1],
                        front_counter=changes[0][2],
                        suffix_counter=changes[1][2],
                        kind="restart" if j else "cancel",
                        **event,
                    ),
                )
                print(i, j, count, event["repair"], flush=True)
                time.sleep(a.cool)
                thermal.verify(before, thermal.sample())
        if hits == 0:
            raise RuntimeError("No active corrections during replacement")
        f.write(
            "complete.json",
            dict(
                **vars(a),
                samples=len(blocks) * 2,
                active=edited,
                suffix_actions=hits,
                late=deadlines,
                bank=g.stats()["text_bytes"],
            ),
        )


if __name__ == "__main__":
    main()
