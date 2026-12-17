"""Isolated timing comparison at the output shape in the release notes.

This overrides geometry inside a fresh research process before the worker
loads. It neither registers a product geometry nor changes the display clock.
"""

import argparse
import json
import sys

JOBS = {
    "raster4": (4, "native"),
    "raster2": (2, "native"),
    "rastersplit": (2, "released"),
}
MOTION = {job: (arm,) for job, (_, arm) in JOBS.items()}
SHIFTS = (3, 11, 19, 27)
RATE = 27.2
INTERVAL = 4200
REST = 5400


def image(job):
    """MUSIQ on eight actual displayed frames. No pose-tracker bars or resizing."""
    import numpy as np
    import torch
    from inputs import ROOT

    from phase3 import score_iqa as iq

    source = ROOT.parent / job
    done = json.loads((source / "complete.json").read_text())
    if done["thermal_us"] != {"SW": 0, "HW": 0} or done["clips"] != 32:
        raise ValueError("Incomplete or thermally limited run")
    clips = [json.loads(s) for s in (source / "clips.jsonl").read_text().splitlines()]
    if len(clips) != done["clips"]:
        raise ValueError("Missing grid measurements")
    net = iq.evaluator()
    with torch.inference_mode(), (ROOT / "technical.jsonl").open("x") as log:
        for c in clips:
            dig = c["digest"]
            v = iq.verify(source / (dig + ".npy"), dig, paper_grid=True)
            idx = iq.samples(len(v), 89 + c["offset"])
            x = torch.from_numpy(v[idx]).permute(0, 3, 1, 2).float().div_(255)
            values = torch.cat([net(z).reshape(-1) for z in x.split(2)]).numpy()
            if len(values) != 8 or not np.isfinite(values).all():
                raise ValueError("Missing technical score")
            label = {k: c[k] for k in ("key", "shift", "method", "digest")}
            print(
                json.dumps({**label, "musiq": values.tolist()}, allow_nan=False),
                file=log,
                flush=True,
            )
    (ROOT / "complete.json").write_text(
        json.dumps({"rows": len(clips), "job": job, "weights": iq.SHA})
    )


def main():
    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Set size before importing any renderer")
    geometry.WIDTH, geometry.HEIGHT = 768, 512

    import fixed as f
    import torch

    from phase3.graphs import streaming_options

    from .combined import Wide
    from .crossed import Adaptive
    from .panel import execute

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=JOBS)
    streaming_options(p)
    args = p.parse_args()
    if (
        (f.WIDTH, f.HEIGHT) != (768, 512)
        or not args.freeze_text
        or args.cue_cache
        or args.swap_cues
    ):
        p.error("Expected frozen speaking cues at 768 × 512")
    args.native_steps, arm = JOBS[args.family]
    args.shifts = list(SHIFTS)
    args.seed, args.seed_offset = 41917, 51889
    args.period_ms, args.rest_ms = INTERVAL, REST
    args.cases = list(range(8))
    if arm == "native":
        experiment = Adaptive()
        # Use the two fixed portraits in their ordinary roster/order.
        experiment.design = None
    else:
        experiment = Wide(False)
        experiment.paper_grid = True
    experiment.methods = (arm,)
    with torch.inference_mode():
        execute(args, experiment)


if __name__ == "__main__":
    main()
