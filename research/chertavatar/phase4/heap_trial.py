"""Measure GC interactions on the same paced renderer and transport."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import fixed as f
from prompt import RATE
from research.chertavatar.phase2 import pace

from phase3 import thermal
from phase3.cadence import play
from phase3.graphs import streaming_options
from phase3.pace import MODES, prepare

from .heap_policy import collision, stationary


def compare_heap(worker, enabled):
    call = worker
    original = call.measure

    async def measure(*args):
        # Stress comparisons are paired in one process and release the freeze
        # between calls. This scope is a test fixture, never a serving policy.
        with stationary(enabled) as info:
            result = await collision(call, original, RATE, *args)
        result["heap"] = info
        return result

    call.measure = measure


def stress(label, runner):
    compare_heap(runner.worker, label == "heap7")


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    streaming_options(p)
    p.add_argument("--policy", choices=("fresh", "resident", "stress"), required=True)
    args, remaining = p.parse_known_args()
    sources = Path(__file__).parent
    policy = args.policy
    names = {"fresh": ("joint7",), "resident": ("heap7",)}.get(
        policy, ("joint7", "heap7")
    )
    cfg = MODES["joint7"]
    modes = dict.fromkeys(names, cfg)
    engines = []
    if not cfg.span:
        raise ValueError("Unexpected encoder configuration")

    with ExitStack() as lifecycle:

        def setup(b):
            arms = prepare(
                b,
                options=args,
                engines=engines,
                modes=modes,
                extra_sources=sources.glob("heap*.py"),
            )
            if policy != "stress":
                # One pre-call snapshot, never freeze in the natural loop.
                info = lifecycle.enter_context(stationary(policy == "resident"))
                f.write("heap.json", info)
            return arms

        pace.main(
            extra=modes,
            tune=stress if policy == "stress" else None,
            encoders=dict.fromkeys(modes, partial(play, span=cfg.span)),
            prepare=setup,
            argv=remaining,
        )
    if engines:
        engine, before = engines[0]
        f.write(
            "counters.json",
            {**engine.stats(), "thermal_us": thermal.verify(before, thermal.sample())},
        )


if __name__ == "__main__":
    main()
