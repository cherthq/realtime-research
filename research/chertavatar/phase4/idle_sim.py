"""Run idle clock decisions with the real sender and dummy PCM and pixels."""

import argparse
import csv
import itertools
import time
from pathlib import Path
from unittest.mock import patch

from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE

from .idle_clock import Sender
from .shadow import replay

PROFILES = ((0.30, 0.19), (0.33, 0.22), (0.37, 0.25))


def sweep(dest, source):
    loop = VirtualLoop()
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            dest.open("x", newline="") as f,
        ):
            writer = None
            for (case, trace), speed, phase, lag, name in itertools.product(
                replay(source),
                PROFILES,
                range(32),
                (0.0, 0.04, 0.10),
                ("joint7", "even7"),
            ):
                sender = Sender(name, None)
                row = loop.run_until_complete(
                    simulate(
                        phase,
                        "stream7",
                        0,
                        speed,
                        ACTIVE_RESERVE,
                        REPLACE_RESERVE,
                        lag,
                        trace=trace,
                        projection=sender,
                    )
                )
                row.update(
                    case=case,
                    mode=name,
                    attempts=sender.attempts,
                    edits=int(bool(sender.issued)),
                )
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)
    finally:
        loop.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("availability", type=Path)
    args = p.parse_args()
    sweep(args.output, args.availability)
