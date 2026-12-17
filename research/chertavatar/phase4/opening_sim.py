"""Permit fewer future samples in the *first* speech request only.

A scheduling upper bound for a renderer that can accept variable lookahead.
The test substitutes fixed compute times. Never install on the live worker.
"""

import argparse
import csv
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

from realtime.contracts import FRAME_SAMPLES as FS
from realtime.scripts.resume_replay import VirtualLoop
from research.chertavatar.phase2.simulate import simulate
from research.chertavatar.phase2.stream import ACTIVE_RESERVE, REPLACE_RESERVE, STEP

from phase3.deadline import ReceiptGate

from .idle_sim import PROFILES
from .shadow import replay


def fits(runner, parent, observed):
    now = time.monotonic()
    receipt = runner.receipt_gate
    tick = parent.position // FS
    if tick < 57 or not receipt.stable(now) or (tick - 25) % STEP:
        return False
    lead = (tick - receipt.tick) * 0.04 - (now - receipt.at)
    first, second = (0.38, 0.26) if (tick - 25) % 32 == 0 else (0.26, 0.38)
    gather = (2 * STEP + 7 - observed) * 0.04
    return lead >= max(first, max(first, gather) + second - 0.64) + 0.165


class Opening:
    def __init__(self, minimum, protect=False):
        if minimum not in (0, 3, 4, 7):
            raise ValueError("Unsupported minimum")
        self.minimum = minimum
        self.protect = protect
        self.attempts = 0
        self.used = 7

    def __call__(self, runner):
        if runner.look != 7 or runner.max_listen or runner.prepare_idle:
            raise ValueError("Only the ordinary seven-tick policy")
        original = runner._plan
        if self.protect:
            runner.receipt_gate = ReceiptGate()

        def plan():
            runner.look = 7
            default = original()
            b = runner.worker.buffer
            if (
                not b.receiving
                or b.position
                or not runner.sent.position
                or (default and default[1])
            ):
                return default
            available = len(b.samples) // FS - STEP
            if self.minimum <= available < 7:
                runner.look = available
                earlier = original()
                if (
                    earlier
                    and earlier[1]
                    and (not self.protect or fits(runner, earlier[0], available + STEP))
                ):
                    self.used = min(self.used, available)
                    self.attempts += 1
                    return earlier
                runner.look = 7
            return default

        runner._plan = plan


EXTRA = ("gpu", "provider", "wire120")


def sweep(dest, source, protect=False):
    loop = VirtualLoop()
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            dest.open("x", newline="") as f,
        ):
            writer = None
            for (case, trace), speed, phase, lag, look in product(
                [*replay(source), ("stress", None)]
                + ([(k, None) for k in EXTRA] if protect else []),
                PROFILES,
                range(32),
                (0.0, 0.04, 0.10),
                (7, 3) if protect else (7, 3, 0, 4),
            ):
                gate = Opening(look, protect and look != 7)
                row = loop.run_until_complete(
                    simulate(
                        phase,
                        "stream7",
                        0 if trace else (80 if case in EXTRA else 100),
                        speed,
                        ACTIVE_RESERVE,
                        REPLACE_RESERVE,
                        lag,
                        challenge="normal"
                        if trace
                        else (case if case in EXTRA else "combined120"),
                        trace=trace,
                        tune=gate,
                    )
                )
                row.update(
                    case=case, minimum=look, used=gate.used, attempts=gate.attempts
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
    p.add_argument("--protect", action="store_true")
    args = p.parse_args()
    sweep(args.output, args.availability, args.protect)
