"""Screen idle-only encoder admission on the actual virtual queue."""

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

from .onset import install

# 1000 is larger than any pending queue. It records the same discards as
# the other arms while encoding every packet as soon as it becomes head.
LEADS = (1000, 6, 7, 8, 9)
TIMES = (25, 50, 80)
PROFILES = ((0.48, 0.560), (0.330, 0.210))
CONDITIONS = ("normal", "gpu", "receipt", "later4")
POLICIES = ("joint7", "paced7")


def configure(policy, count, runner):
    if count not in LEADS:
        raise ValueError("Unknown encoder budget")
    install(policy, runner)
    runner.encoder_lead = count


def screen(dest, quick=False, confirm=False):
    loop = VirtualLoop()
    conditions, profiles, times, leads, packet = (
        CONDITIONS,
        PROFILES,
        TIMES,
        LEADS,
        200,
    )
    if confirm:
        conditions = ("normal", "combined120", "provider", "later5", "wire120")
        profiles = ((0.540, 0.48), (0.356, 0.235))
        times = (20, 45, 70)
        leads = (1000, 7)
        packet = 120
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            dest.open("x", newline="") as f,
        ):
            writer = None
            designs = itertools.product(
                conditions[:1] if quick else conditions,
                profiles,
                times,
                POLICIES,
                range(32),
                leads,
            )
            for challenge, profile, ms, policy, i, lead in designs:
                row = loop.run_until_complete(
                    simulate(
                        i,
                        "stream7",
                        packet,
                        profile,
                        ACTIVE_RESERVE,
                        REPLACE_RESERVE,
                        0.04,
                        challenge,
                        tune=partial(configure, policy, lead),
                        codec_ms=ms,
                    )
                )
                row.update(mode=policy, lead=lead)
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)
    finally:
        loop.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    options = parser.parse_args()
    screen(options.output, options.quick, options.confirm)
