"""Which Gaussian draws transmit an observed failure?

The same-phase donor is for diagnosis only. No access to future frames
or new stochastic behavior in a live renderer is proposed here.
"""

import argparse
import itertools
import random
import time
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from .horizon import CYCLE
from . import noise_axis
from .intervals import write
from .stability import deviations

CELLS = ("all", "rest", "one", "dc", "ac", "static", "diff", "z0", "z1", "z2", "z3")


def mix(current, other, cell):
    """Orthogonal swaps before BF16 rounding, for the four new codes."""
    if (
        cell not in CELLS
        or current.shape != other.shape
        or current.ndim != 3
        or current.shape[0] != 4
        or current.dtype != other.dtype
    ):
        raise ValueError("Expected equal [4, locations, features] draws")
    if cell in ("all", "one"):
        return other
    if cell == "rest":
        return current
    x = current.float()
    y = other.float()
    if cell.startswith("z"):
        j = int(cell[-1])
        x = x.clone()
        x[j] = y[j]
        return x.to(current.dtype)
    delta = (y - x).mean(1 if cell in ("dc", "ac") else 0, keepdim=True)
    replace = x + delta if cell in ("dc", "static") else y - delta
    return replace.to(current.dtype)


@contextmanager
def switch(rng, alt, cell, split, projection=None):
    import history
    import torch

    draw = history.worker.noise_video_state
    seen = []

    def swap(*args, **kwargs):
        state, tools = draw(*args, **kwargs)
        z = state.latent
        if (
            tuple(z.shape) != (1, 2304, 128)
            or kwargs["conditionings"]
            or kwargs.get("initial_latent") is not None
            or kwargs.get("noise_scale", 1.0) != 1.0
        ):
            raise ValueError("Unexpected initial state")

        def sample(source):
            gen = torch.Generator(device=z.device)
            gen.set_state(source)
            return torch.randn(*z.shape, generator=gen, device=z.device, dtype=z.dtype)

        if not torch.equal(z, sample(rng)):
            raise AssertionError("Independent noise draw did not reproduce")
        donor = sample(alt)[:, -768:].reshape(4, 192, 128)
        active = z[:, -768:].reshape_as(donor)
        if projection is not None and cell != "rest":
            v = noise_axis.transfer(active, donor, cell, projection)
        else:
            v = mix(active, donor, cell)
        active.copy_(v)
        seen.append(True)
        return state, tools

    with patch.object(history.worker, "noise_video_state", swap):
        yield
    if len(seen) != (2 if split else 1):
        raise ValueError("Wrong number of samples")


def main():
    import fixed as f
    import torch

    from phase3 import thermal

    from .baseline import digest, measure, solver
    from .boundary import restore
    from .factor import exchange
    from .probe import reference, tools

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--target", type=int, default=107)
    p.add_argument("--earlier", type=int, nargs="+", default=[32, 57, 82])
    p.add_argument("--cool", type=float, default=0.31)
    p.add_argument("--test", action="store_true")
    p.add_argument("--decompose", action="store_true")
    a = p.parse_args()
    src = f.ROOT.parent / a.source
    cfg, x, log = reference(src)
    query = a.target
    donors = a.earlier
    if (
        any(i < 0 or i >= query or (query - i) % CYCLE for i in donors)
        or len(set(donors)) != len(donors)
        or query + 4 >= len(log)
    ):
        raise ValueError("Earlier controls must have the same audio phase")
    axes = [pair for d in donors for pair in ((d, query), (query, d))]
    cells = noise_axis.CELLS if a.decompose else CELLS
    trials = [(i, k, name) for (i, k), name in itertools.product(axes, cells)] + [
        (i, i, "rest") for i in [query, *donors]
    ]
    random.Random(17122026).shuffle(trials)
    if a.test:
        trials = [
            (query, query, "rest"),
            (query, donors[0], "dc3" if a.decompose else "one"),
        ]
    b = f.start()
    results = []
    scale = np.median([v["light"] for v in log[:CYCLE]])
    with torch.inference_mode(), solver(b, 4):
        projection = None
        if a.decompose:
            from .photometry import calibrate

            projection = noise_axis.basis(calibrate(b, cfg["portrait"]))
            if not a.test:
                write(
                    f.ROOT / "draws.csv",
                    noise_axis.scan(src, log, projection, b.dtype, b.device),
                )
        g, base = tools(b, cfg, x)
        states = {
            i: restore(src, i, base[4], log[i])
            for start in [query, *donors]
            for i in range(start, start + 5)
        }
        before = thermal.sample()
        for k, (src_i, dest, name) in enumerate(trials):
            lights = []
            h = states[src_i]
            same = src_i == dest
            exact = 0
            with switch(h[2], states[dest][2], name, cfg["mode"] == "fast", projection):
                h, y, _ = measure(b, h, x, query * 32, cfg["mode"], g)
            for j in range(4):
                if j:
                    if j == 1 and name in ("all", "rest"):
                        h = exchange(h, states[dest + 1])
                    h, y, _ = measure(b, h, x, (query + j) * 32, cfg["mode"], g)
                unchanged = f.hasharr(y) == log[src_i + j]["sha"]
                exact += int(unchanged)
                if same or (not j and name == "rest"):
                    reference_state = states[src_i + j + 1]
                    if not unchanged or digest(h) != digest(reference_state):
                        raise AssertionError("Failed identity replay")
                elif not j and unchanged:
                    raise RuntimeError("No-op intervention")
                clock = dest if j and name in ("all", "rest") else src_i
                if not torch.equal(h[2], states[clock + j + 1][2]):
                    raise RuntimeError("Unexpected change to RNG advance")
                lights.extend(y[:, 2::6, 2::6].mean(axis=(1, 2, 3)))
                time.sleep(a.cool)
            results.append(
                {
                    "history": src_i,
                    "donor": dest,
                    "arm": "plain" if same else name,
                    "unchanged": exact,
                    "first": min(lights[:32]),
                    "after": min(lights[32:]),
                    **deviations(lights, scale),
                }
            )
            if k % 4 == 0:
                print(k + 1, len(trials), src_i, dest, name)
                thermal.verify(before, thermal.sample())
        thermal.verify(before, thermal.sample())
    write(f.ROOT / "noise.csv", results)
    f.write("complete.json", {**vars(a), "rows": len(results)})


if __name__ == "__main__":
    main()
