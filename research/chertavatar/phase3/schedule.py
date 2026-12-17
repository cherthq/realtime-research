"""Bounded virtual test of the first speech boundary with the real queue."""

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

from .deadline import CUSHION, configure


def run(dest, confirm):
    if confirm:
        trials = (
            "normal",
            "provider",
            "wire80",
            "wire120",
            "combined120",
            "later4",
            "later5",
        )
        budgets = ((0.36, 0.235), (0.415, 0.27))
        packets = (20, 120, 240)
        modes = ("carry7", "recent7")
    else:
        trials = (
            "normal",
            "provider",
            "gpu",
            "receipt",
            "combined40",
            "combined80",
            "later3",
        )
        budgets = ((0.37, 0.24), (0.43, 0.30))
        packets = (100, 200)
        modes = ("carry7", "inset7", *CUSHION)
    loop = VirtualLoop()
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            dest.open("x", newline="") as stream,
        ):
            writer = None
            for challenge, profile, packet, i, arm in itertools.product(
                trials,
                budgets,
                packets,
                range(32),
                modes,
            ):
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
                        tune=partial(configure, arm),
                    )
                )
                row["mode"] = arm
                row["nominal_reserve"] = 0.20 if arm in CUSHION else REPLACE_RESERVE
                row["fallback"] = int(arm == "recent7")
                if writer is None:
                    writer = csv.DictWriter(stream, list(row))
                    writer.writeheader()
                writer.writerow(row)
    finally:
        loop.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--confirm", action="store_true")
    args = cli.parse_args()
    run(args.output, args.confirm)
