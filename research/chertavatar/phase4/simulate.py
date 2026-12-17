"""Exercise the same media queues as the real research player on a virtual clock."""

import argparse
import csv
import itertools
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE

from .onset import PROFILES, install


def run(dest, modes, confirm=False, quick=False, stress=False):
    if stress and (confirm or quick):
        raise ValueError("Run network challenges as a separate test")
    phases = range(32)
    lag = (0.04,)
    if stress:
        profiles = ((0.290, 0.2), (0.33, 0.205), (0.40, 0.28), (0.455, 0.299))
        lag = (0.015, 0.07, 0.11)
        sizes = (40, 160, 260)
        tests = ("normal", "gpu", "provider", "receipt", "later4", "combined120")
        phases = range(1, 32, 4)
    elif confirm:
        tests = (
            "normal",
            "receipt",
            "provider",
            "gpu",
            "wire80",
            "wire120",
            "combined120",
            "later4",
            "later5",
        )
        profiles = ((0.356, 0.230), (0.415, 0.270))
        sizes = (20, 120, 240)
    else:
        tests = ("normal", "provider", "gpu", "combined40", "combined80", "later3")
        profiles = ((0.37, 0.24), (0.43, 0.30))
        sizes = (100, 200)
    if quick:
        tests = tests[:2]
    loop = VirtualLoop()
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            dest.open("x", newline="") as f,
        ):
            writer = None
            for test, profile, packet, i, ms, name in itertools.product(
                tests, profiles, sizes, phases, lag, modes
            ):
                policies = []

                def apply(label, runner, policies=policies):
                    policies.append(install(label, runner))

                row = loop.run_until_complete(
                    simulate(
                        i,
                        "stream7",
                        packet,
                        profile,
                        ACTIVE_RESERVE,
                        REPLACE_RESERVE,
                        ms,
                        test,
                        tune=partial(apply, name),
                    )
                )
                (p,) = policies
                choices = p.chosen if p else []
                row.update(
                    mode=name,
                    admitted=len(choices),
                    padded=choices[-1][1] if choices else 0,
                )
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)
    finally:
        loop.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("file", type=Path)
    cli.add_argument("--methods", nargs="+", default=["joint7", *PROFILES])
    cli.add_argument("--confirm", action="store_true")
    cli.add_argument("--quick", action="store_true")
    cli.add_argument("--stress", action="store_true")
    a = cli.parse_args()
    run(a.file, a.methods, a.confirm, a.quick, a.stress)
