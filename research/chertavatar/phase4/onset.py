"""Admit a real speech prefix just before a replaceable listening boundary.

The worker, renderer, epoch and send/playback frontiers retain their ordinary
meaning. The only degrees of freedom are the unissued parent and how much
known listening time precedes the first actual source sample.
"""

import asyncio
import math
import time
from dataclasses import dataclass

from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import SAMPLE_RATE as RATE
from research.chertavatar.phase2.stream import FIRST, MAX_PENDING, STEP

from phase3.deadline import ReceiptGate

TICK = FS / RATE


@dataclass(frozen=True)
class Costs:
    front: float = 0.365
    back: float = 0.240
    claim: float = 0.200
    following: float = 0.230
    maximum: int = 8
    runway: float = 0.0
    shadow: float = 0.0
    final_check: bool = False

    def __post_init__(self):
        if not 0 <= self.maximum <= STEP // 2:
            raise ValueError("Only the supported prefix range may be scheduled")
        if min(self.front, self.back, self.claim, self.following) <= 0:
            raise ValueError("Expected positive service-time budgets")

    def bounds(self, tick, samples, pad, load, receiving):
        """Required lead now and the point beyond which waiting risks a miss."""
        if tick < FIRST + 32 or (tick - FIRST) % STEP:
            raise ValueError("No profile for that checkpoint")
        if not 0 <= pad <= self.maximum or samples <= 0 or (pad and not receiving):
            raise ValueError("Invalid first interval")
        front = (tick - FIRST) % 32 == 0
        here, then = (self.front, self.back) if front else (self.back, self.front)
        slow = max(0.0, load - 0.51)
        first = here + slow + self.claim
        if not receiving:
            return first, first
        # At 1x ingress, the next packet needs 39-pad real source ticks in
        # total. Its renderer cannot begin until the current render is done.
        # No invented speech, future arrivals or end-of-response prediction.
        collect = max(0.0, (2 * STEP + 7 - pad) * TICK - samples / RATE)
        next_lead = (
            max(here + slow, collect) + then + slow + self.following - STEP * TICK
        )
        return max(first, next_lead), first


def wait_for_full(until, first, elapsed, required, margin):
    """Could 23 ticks of audio plausibly fit on this very same boundary?

    A 100-120 ms first delivery leaves about 800 ms of the required
    920 ms. Use the smaller of that estimate and the actual shortage.
    The forecast is a veto on speculative padding only. It never licenses
    a packet, changes future audio or delays the ordinary scheduler.
    """
    missing = min(required * TICK, max(0.0, 0.80 - elapsed))
    return not required or until + margin >= first + missing


class Admission:
    def __init__(self, runner, costs):
        if runner.look != 7 or not runner.allow_replacement or runner.receipt_gate:
            raise ValueError("Need an ordinary 16 + 7 replaceable queue")
        self.original = runner._plan
        self.r = runner
        self.costs = costs
        self.progress = runner.receipt_gate = ReceiptGate()
        self.chosen = []
        self.wake = None

    def plan(self):
        if self.wake is not None:
            self.wake.cancel()
            self.wake = None
        original = self.original()
        r = self.r
        b = r.worker.buffer
        if (
            b.position
            or not len(b.samples)
            or not r.sent.position
            or any(x.item.speech_samples for x in r.queue)
            or not r.allow_replacement
            or r.look != 7
        ):
            return original
        now = time.monotonic()
        if not self.progress.stable(now):
            return original
        # At most half of this packet may be preexisting listening time.
        samples = len(b.samples)
        required = max(0, STEP + r.look - samples // FS) if b.receiving else 0
        onset = r.worker.arrivals.times.get(1, now)
        elapsed = max(0.0, now - onset)
        if r.worker.arrivals.epoch != b.epoch:
            return original
        edges = r._edges()
        for i, edge in enumerate(edges):
            tick = edge.position // FS
            if tick < 57 or (tick - FIRST) % STEP:
                continue
            if i == len(edges) - 1 and len(r.queue) >= MAX_PENDING:
                break
            until = (edge.position - r.published) / RATE - (now - self.progress.at)
            pad = required
            if self.costs.runway and b.receiving:
                # Charge the entire stream against the first arrival, not the
                # last callback. A 200 ms packet need not imply a 200 ms lead.
                bound = self.costs.runway - until - min(elapsed, samples / RATE)
                pad = max(required, math.ceil(bound / TICK - 1e-6))
            if pad > self.costs.maximum:
                continue
            needed, first = self.costs.bounds(
                tick, samples, pad, r.compute_ema, b.receiving
            )
            if until < needed:
                continue
            if (
                original is not None
                and original[1]
                and edge.position >= original[0].position
            ):
                return original
            if (
                pad
                and not self.costs.final_check
                and self.costs.shadow
                and wait_for_full(until, first, elapsed, required, self.costs.shadow)
            ):
                return original
            # Receiver ticks wake the planner. Don't enter another idle
            # render if it would block a viable slot on the next wakeup.
            if self.costs.runway and pad and until > needed + 0.066:
                if until > needed + 0.50 and original is not None:
                    return original
                # Avoid head-of-line blocking on an idle pair during a
                # partial admission. An independent wakeup covers stalled
                # arrivals or a loss of receiver progress.
                self.wake = asyncio.get_running_loop().call_later(
                    0.038, r.worker.generation_ready.set
                )
                return None
            if not self.costs.runway and pad and until > first + 0.066:
                if i + 1 < len(edges) or until > first + 0.4:
                    return None if until < first + 0.4 else original
                return original
            if (
                pad
                and self.costs.final_check
                and wait_for_full(until, first, elapsed, required, self.costs.shadow)
            ):
                return original
            self.chosen.append((tick, pad, until))
            return edge, True, pad
        return original


PROFILES = {
    "bound7": Costs(maximum=0),
    "meet7": Costs(),
    "spare7": Costs(claim=0.235, following=0.320),
    "floor7": Costs(runway=1.54),
    "floorb7": Costs(runway=1.60),
    "floorc7": Costs(runway=1.48),
    "paced7": Costs(claim=0.270, runway=1.48),
    "pacedb7": Costs(claim=0.270, runway=1.60),
    "pacedc7": Costs(claim=0.310, runway=1.48),
    "guard20": Costs(claim=0.270, runway=1.48, shadow=0.020),
    "guard40": Costs(claim=0.270, runway=1.48, shadow=0.040),
    "guard80": Costs(claim=0.270, runway=1.48, shadow=0.080),
    "choose20": Costs(claim=0.270, runway=1.48, shadow=0.020, final_check=True),
    "choose40": Costs(claim=0.270, runway=1.48, shadow=0.040, final_check=True),
}


def install(label, runner):
    if label.startswith("shift"):
        from .rebase import LIMITS, Policy

        return Policy(runner, LIMITS[label])
    if label in PROFILES:
        policy = Admission(runner, PROFILES[label])
        runner._plan = policy.plan
        return policy
    if label != "joint7":
        raise ValueError("Unknown scheduler")
    return None
