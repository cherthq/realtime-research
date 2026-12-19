"""Randomize candidate order within a block. Each arm owns its whole trajectory."""

import argparse
import random
import time

import fixed as f
import numpy as np
import torch

from phase3 import thermal
from phase3.engine import Renderer
from phase3.rollout import open_portrait
from phase4.deferred import install

from .arrival import CONTEXTS
from .baseline import digest, engine, pose, solver
from .cadence import ALL as CADENCE
from .field import EYE, POSTURE
from .gate import POLICIES
from .impulse import ARMS as IMPULSE
from .rest import POLICIES as REST
from .prior import ARMS as PRIOR
from .revision import ARMS as RENEW
from .trajectory import POLICIES as TRACKS
from .route import LocalRead
from .sequence import signal
from .timing import TIMING
from .visibility import ARMS as VISIBLE


REVISION = RENEW + TRACKS


def packets(r, cp, g, x, i, arm):
    r.restore(cp)
    cue = g.interval_cue

    def packet(idx):
        t = (32 * i + 16 * idx) * f.FS
        p = x[t : t + 23 * f.FS]
        cue.prepare(arm, p)
        y = r.render(p, 2, None)
        if cue.task is not None:
            raise ValueError("Skipped cue")
        return y

    front, one = f.timed(packet, 0)
    back, two = f.timed(packet, 1)
    if r.cursor.position != (f.START + 32 * (i + 1)) * f.FS or r.cursor.kv:
        raise ValueError("Invalid packet boundary")
    return np.concatenate([front, back]), one, two


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, choices=[2, 4], default=4)
    p.add_argument("--seed", type=int, default=921401)
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument(
        "--kind",
        choices=(
            "mouth",
            "eyes",
            "posture",
            "context",
            "timing",
            "visibility",
            "impulse",
            "rest",
            "cadence",
            "revision",
            "prior",
        ),
        default="mouth",
    )
    p.add_argument("--layer", type=int, default=28)
    p.add_argument("--portraits", default="call02,call07")
    p.add_argument("--cool", type=float, default=0.2)
    p.add_argument("--style", action="store_true")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=tuple(
            sorted(
                set(
                    POLICIES
                    + EYE
                    + POSTURE
                    + tuple(CONTEXTS)
                    + tuple(TIMING)
                    + tuple(REST)
                    + tuple(IMPULSE)
                    + tuple(VISIBLE)
                    + CADENCE
                    + tuple(PRIOR)
                    + REVISION
                )
            )
        ),
        default=["plain", "hold", "high", "low", "spare"],
    )
    p.add_argument("--verify")
    args = p.parse_args()
    if len(set(args.arms)) != len(args.arms):
        raise ValueError("Duplicate condition")
    if args.kind == "context" and (
        args.steps != 4 or not set(args.arms) <= set(CONTEXTS)
    ):
        raise ValueError("Require full four-step render and supported context rules")
    if args.kind == "timing" and (
        args.steps != 4 or not set(args.arms) <= set(TIMING) or "plain" not in args.arms
    ):
        raise ValueError("Need matched four-step timing conditions")
    if args.kind == "visibility" and (
        args.steps != 4
        or args.style
        or not set(args.arms) <= set(VISIBLE)
        or (len(args.arms) > 1 and "plain" not in args.arms)
    ):
        raise ValueError("Need matched visibility controls or one fixed arm")
    if args.kind == "cadence" and (
        args.steps != 4
        or args.style
        or not set(args.arms) <= set(CADENCE)
        or "plain" not in args.arms
    ):
        raise ValueError("Expected paired four-step cue study")
    if args.kind == "prior" and (
        args.steps != 4
        or args.style
        or not args.mixed
        or not set(args.arms) <= set(PRIOR)
        or "plain" not in args.arms
    ):
        raise ValueError("Expected paired, untrimmed four-step acoustic study")
    if args.kind == "revision" and (
        args.steps != 4
        or args.style
        or not set(args.arms) <= set(REVISION)
        or "plain" not in args.arms
        or not args.mixed
    ):
        raise ValueError("Expected paired, untrimmed four-step re-evaluation")
    if args.kind == "impulse" and (
        args.steps != 4
        or args.style
        or not set(args.arms) <= set(IMPULSE)
        or "plain" not in args.arms
    ):
        raise ValueError(
            "Expected unstyled four-step intervention with a plain control"
        )
    if args.kind == "rest" and (
        args.steps != 4
        or args.layer != 28
        or args.style
        or not set(args.arms) <= set(REST)
        or "plain" not in args.arms
    ):
        raise ValueError("Require four-step matched rest screen at layers 28-31")
    if args.kind in (
        "mouth",
        "context",
        "timing",
        "visibility",
        "cadence",
        "impulse",
        "rest",
        "revision",
        "prior",
    ):
        context = None
        b = f.start()
    else:
        from .profiles import extra

        b, context = extra(args.kind)
    x = signal(args.blocks, args.mixed)
    people = args.portraits.split(",")
    tests = args.arms
    f.write("protocol.json", dict(**vars(args), pcm=f.hasharr(x)))
    rng = random.Random(1842)
    count = 0
    with torch.inference_mode(), solver(b, args.steps):
        open_portrait(b, "call02", args.seed)
        visibility = None
        if args.kind == "rest":
            from .rest import reader

            cue = reader(b.device)
        elif args.kind == "impulse":
            from .impulse import Pulse

            cue = None
        elif args.kind == "prior":
            from .prior import pair

            cue = None
        elif args.kind == "revision":
            from .revision import pair

            cue = None
        elif args.kind == "cadence":
            from .cadence import pair

            cue = None
        elif args.kind == "visibility":
            from .visibility import Visibility

            visibility = Visibility(
                b.device, args.arms[0] if len(args.arms) == 1 else None
            )
            pair = visibility.pair
            cue = None
        elif args.kind == "context":
            from .update import pair

            cue = None
        elif args.kind == "timing":
            from .timing import pair

            cue = None
        elif context is None:
            cue = LocalRead(b.device, args.steps, args.layer)
        else:
            from .profiles import PortraitRead

            cue = PortraitRead(b, args, context)
            del context
            torch.cuda.empty_cache()
        g = engine(b, serial=True, cue=cue, visibility=visibility)
        install(g)
        if cue and len(cue.bound_rows) != 4 * args.steps:
            raise ValueError("Incomplete projection bank")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print(
            "captured", len(cue.bound_rows) if cue else 0, torch.cuda.memory_reserved()
        )
        before = thermal.sample()
        for who in people:
            seed = args.seed + int(who[-2:]) - 1
            _, initial, style = pose(b, who, seed, args.style)
            if args.kind == "impulse":
                pair = Pulse(who, b.device).pair
            if cue:
                cue.reset(who)
            r = Renderer(b, engine=g, trim=args.style, **(style or {}))
            owners = dict.fromkeys(tests, r.cursor)
            np.save(f.ROOT / (who + ".npy"), initial, allow_pickle=False)
            f.append(
                "guards.jsonl",
                {"portrait": who, "seed": seed, "initial": f.hasharr(initial)},
            )
            for i in range(args.blocks):
                order = tests.copy()
                rng.shuffle(order)
                hashes = set()
                for arm in order:
                    reads = None
                    if cue:
                        y, one, two = packets(r, owners[arm], g, x, i, arm)
                        if args.kind == "rest":
                            reads, cue.changes = cue.changes, []
                            if len(reads) != 2:
                                raise ValueError("Missing contrast decision")
                    else:
                        y, one, two, reads = pair(r, owners[arm], x, i, arm)
                    owners[arm] = r.cursor
                    state = digest(r.cursor.state)
                    hashes.add(state[2])
                    shot = f.hasharr(y)
                    if arm in ("plain", "check") and args.verify:
                        prior = np.load(
                            f.ROOT.parent / args.verify / f"{who}-fast-{i}.npy",
                            allow_pickle=False,
                        )
                        if not np.array_equal(prior, y):
                            raise ValueError(("Identity failed", who, i))
                    f.append(
                        "blocks.jsonl",
                        {
                            "portrait": who,
                            "i": i,
                            "method": arm,
                            "ms": one + two,
                            "front": one,
                            "back": two,
                            "sha": shot,
                            "state": state,
                            "prefix_bytes": 0,
                            "reads": reads,
                        },
                    )
                    np.save(f.ROOT / f"{who}-{arm}-{i}.npy", y, allow_pickle=False)
                    count += 1
                    if args.cool:
                        time.sleep(args.cool)
                if len(hashes) != 1:
                    raise ValueError("Different random draws")
                if i % 4 == 0:
                    thermal.verify(before, thermal.sample())
                    print(who, i, count, dict(cue.writes) if cue else "")
        thermal.verify(before, thermal.sample())
        if cue and set(cue.arms.values()) != {2 * args.blocks * len(people)}:
            raise ValueError("Missing capture")
        f.write(
            "complete.json",
            {
                "samples": count,
                "decisions": dict(cue.arms) if cue else {},
                "weights": dict(cue.writes) if cue else {},
                "peak": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "adaptive": g.stats()["cue_switches"],
            },
        )


if __name__ == "__main__":
    main()
