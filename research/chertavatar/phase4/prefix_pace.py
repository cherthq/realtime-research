"""Matched paced calls with and without a shared synthetic opening."""

import argparse
import gc
from pathlib import Path

import fixed as f
import torch
from research.chertavatar.phase2 import pace

from phase3 import thermal
from phase3.graphs import streaming_options
from phase3.pace import MODES, prepare

from .encoded import Cached, encode
from .onset import install
from .prefix import FS, Opening

# A 2 x 3 design. Keep the same opening allocation resident in all arms.
POLICIES = {"hot7": "joint7", "early7": "paced7", "earlyb7": "pacedb7"}


class Trial:
    policies = POLICIES

    def __init__(self, args):
        self.args = args
        self.engines = []
        self.modes = dict.fromkeys(
            (*self.policies.values(), *self.policies), MODES["joint7"]
        )

    def prime(self, b, engine):
        return Opening(b, engine, "call07")

    def build(self, b):
        variants = prepare(
            b,
            options=self.args,
            engines=self.engines,
            modes=self.modes,
            extra_sources=Path(__file__).parent.glob("*.py"),
        )
        engine, _ = self.engines[0]
        self.opening, prime = f.timed(self.prime, b, engine)
        # One-time construction temporaries compete with live decoder activations.
        gc.collect()
        torch.cuda.empty_cache()
        f.write(
            "warmup.json",
            {
                "steps_ms": self.opening.prime_ms,
                "prime_ms": prime,
                "expires": self.opening.end // FS,
                "policies": self.policies,
            },
        )
        for key in self.policies:
            mode, _ = variants[key]
            variants[key] = (mode, self.opening.bind)
        return variants

    def tune(self, label, runner):
        install(self.policies.get(label, label), runner)
        if label not in self.policies:
            return

        def observe(parts, seconds):
            if not isinstance(parts[0], Cached):
                return seconds
            tick = parts[0].audio.sample_start // FS
            index = 1 + (tick - 25) // 32 if tick else 0
            runner._log(
                "opening_hit",
                start=tick,
                ticks=sum(len(p.frames) for p in parts),
                elapsed=seconds,
            )
            # A hit can be much faster than a live render. Use the observed
            # cost of the same synthetic branch at build time for planning.
            return self.opening.prime_ms[index] / 1000

        runner.service_sample = observe


def main(trial_class=Trial):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    streaming_options(p)
    options, argv = p.parse_known_args()
    trial = trial_class(options)
    pace.main(
        extra=trial.modes,
        tune=trial.tune,
        encoders=dict.fromkeys(trial.modes, encode),
        prepare=trial.build,
        argv=argv,
    )
    if trial.engines:
        engine, before = trial.engines[0]
        f.write(
            "counters.json",
            {**engine.stats(), "thermal_us": thermal.verify(before, thermal.sample())},
        )


if __name__ == "__main__":
    main()
