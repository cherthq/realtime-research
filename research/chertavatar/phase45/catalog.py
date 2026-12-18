"""Use exact pre-opened reference entries before reserving the full graph pool."""

import sys
import time
from unittest.mock import patch


def main():
    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Pick size before GPU initialization")
    geometry.WIDTH, geometry.HEIGHT = (640, 480)
    import fixed as f
    import torch

    from phase3 import thermal

    from . import baseline as base

    args = base.arguments().parse_args()
    if not (
        args.modes == "fast"
        and args.serial
        and args.trim
        and args.preflight
        and args.steps == 4
        and args.defer
        and args.look == 7
        and not args.calibrated
        and not args.drop
        and not args.resident
        and not args.motion
    ):
        raise ValueError("Use the specified full four-step render path")
    if args.metronome and (args.open_rest != 5 or args.host_cues != "overlap1"):
        raise ValueError("Keep the 640 presentation trial fixed")
    args.open_first = True
    poses = {}
    engine, pose = base.engine, base.pose

    def reserve(b, *a, **kw):
        original = (b.reference, b.seed, f.take(b))
        if args.metronome:
            counter = thermal.sample()
        try:
            for who in args.portraits.split(","):
                seed = args.seed + int(who[-2:]) - 1
                if args.metronome:
                    time.sleep(args.open_rest)
                (h, initial, style), cost = f.timed(pose, b, who, seed)
                if args.metronome:
                    thermal.verify(counter, thermal.sample())
                    time.sleep(args.open_rest)
                if style is not None:
                    raise ValueError("No additional calibration")
                poses[who] = (seed, h, initial, b.reference)
                f.append(
                    "startup.jsonl",
                    dict(portrait=who, seed=seed, ms=cost, initial=f.hasharr(initial)),
                )
        finally:
            b.reference, b.seed, h = original
            f.put(b, h)
        torch.cuda.empty_cache()
        graph = engine(b, *a, **kw)
        if args.metronome:
            thermal.verify(counter, thermal.sample())
        return graph

    def opened(b, who, seed, calibrated):
        expected, h, initial, reference = poses[who]
        if seed != expected or calibrated:
            raise ValueError("Missing opening state")
        b.seed = seed
        b.reference = reference
        if args.metronome:
            _, elapsed = f.timed(f.put, b, h)
            f.append("restore.jsonl", dict(portrait=who, seed=seed, ms=elapsed))
        else:
            f.put(b, h)
        return h, initial, None

    with patch.object(base, "engine", reserve), patch.object(base, "pose", opened):
        base.main(args)


if __name__ == "__main__":
    main()
