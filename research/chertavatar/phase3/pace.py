"""Compare identical arrivals and playback policies with opt-in model changes."""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import fixed as f
from inputs import digest
from research.chertavatar.phase2 import pace

from . import thermal
from .cadence import play
from .deadline import configure
from .graphs import streaming, streaming_options
from .runtime import MODES, factory


def prepare(b, *, options, engines, modes=MODES, extra_sources=(), before_prime=None):
    f.fresh(b, "call07", 12029)
    graphs = streaming(options)
    if before_prime is not None:
        before_prime(graphs)
    _, ms = f.timed(graphs.prime, b)
    engines.append((graphs, thermal.sample()))
    f.write(
        "graph.json",
        {
            "prime_ms": ms,
            "variants": {k: asdict(v) for k, v in modes.items()},
            **vars(options),
            "sources": {
                p.relative_to(Path(__file__).parent.parent).as_posix(): digest(p)
                for p in (*Path(__file__).parent.iterdir(), *extra_sources)
                if p.suffix in (".py", ".cu")
            },
        },
    )

    return {
        name: (recipe.policy, factory(b, graphs, recipe, portrait="call07"))
        for name, recipe in modes.items()
    }


def main(*, modes=MODES, tune=configure, extra_sources=()):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    streaming_options(p)
    args, remaining = p.parse_known_args()
    engines = []
    pace.main(
        extra=modes,
        tune=tune,
        encoders={
            name: partial(play, span=recipe.span)
            for name, recipe in modes.items()
            if recipe.span
        },
        prepare=partial(
            prepare,
            options=args,
            engines=engines,
            modes=modes,
            extra_sources=extra_sources,
        ),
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
