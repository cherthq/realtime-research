"""Recreate the order of PCM tick arrivals using only recorded availability.

Use dummy PCM. The scheduler still sees only samples already appended.
No trace, recording name or arrival phase is available to the planner.
"""

import argparse
import asyncio
import csv
import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from realtime.contracts import FRAME_SAMPLES as FS
from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE

from .onset import install


@dataclass(frozen=True)
class Schedule:
    times: tuple

    def __post_init__(self):
        if not self.times or not (
            self.times[0] > 0
            and all(math.isfinite(k) for k in self.times)
            and list(self.times) == sorted(self.times)
        ):
            raise ValueError("Unordered release")

    @property
    def start(self):
        return self.times[0]

    @property
    def size(self):
        return len(self.times) * FS

    async def feed(self, buffer, epoch, samples, first):
        n = 0
        for at, batch in itertools.groupby(self.times):
            end = n + sum(1 for _ in batch) * FS
            if n:
                await asyncio.sleep(max(0, first + at - self.start - time.monotonic()))
            if not buffer.append("s", epoch, samples[n:end]):
                raise ValueError("Failed to append source")
            n = end
        if n != len(samples):
            raise ValueError("Missing source samples")


def replay(path):
    with path.open() as stream:
        lines = list(csv.DictReader(stream))
    for name, count in [("answer", 160), ("math", 30), ("search", 118)]:
        items = sorted(
            [row for row in lines if row["case"] == name],
            key=lambda row: int(row["tick"]),
        )
        if [int(i["tick"]) for i in items] != list(range(1, count + 1)):
            raise ValueError("Missing timing record")
        yield name, Schedule(tuple(float(k["ms"]) / 1000 for k in items))


def sweep(destination, source, methods, all_phases):
    loop = VirtualLoop()
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            destination.open("x", newline="") as fp,
        ):
            writer = None
            for (name, schedule), profile, i, method in itertools.product(
                replay(source),
                ((0.30, 0.19), (0.33, 0.22), (0.37, 0.25)),
                range(0, 32, 1 if all_phases else 4),
                methods,
            ):
                installed = []

                def tune(runner, label=method, hold=installed):
                    hold.append(install(label, runner))

                row = loop.run_until_complete(
                    simulate(
                        i,
                        "stream7",
                        0,
                        profile,
                        ACTIVE_RESERVE,
                        REPLACE_RESERVE,
                        0,
                        "normal",
                        tune=tune,
                        trace=schedule,
                    )
                )
                (policy,) = installed
                choices = policy.chosen if policy else []
                row.update(
                    case=name,
                    mode=method,
                    admitted=len(choices),
                    padded=choices[-1][1] if choices else 0,
                )
                if writer is None:
                    writer = csv.DictWriter(fp, list(row))
                    writer.writeheader()
                writer.writerow(row)
    finally:
        loop.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("arrivals", type=Path)
    p.add_argument("--all-phases", action="store_true")
    p.add_argument(
        "--methods",
        nargs="+",
        default=[
            "joint7",
            "paced7",
            "guard20",
            "guard40",
            "guard80",
            "choose20",
            "choose40",
        ],
    )
    args = p.parse_args()
    sweep(args.destination, args.arrivals, args.methods, args.all_phases)
