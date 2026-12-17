"""Budget only a replaceable *first* paired speech packet.

The profile is specific to a warmed 512 x 384 Phase 3 renderer. It cannot
authorize sending a packet, breaking a word, advancing the media clock,
or changing the generation and buffering rules for continuations.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Estimate:
    front: float = 0.41
    back: float = 0.28
    cushion: float = 0.0

    def __call__(self, tick, ema, reserve, available, receiving, listen):
        if tick < 57 or (tick - 25) % 16:
            return ema + reserve
        # Use some of the idle-pair cost as a load signal. On a slowing
        # worker, widen both budgets instead of blindly trusting warm times.
        load = max(0, ema - 0.51)
        first = (
            (self.front if (tick - 25) % 32 == 0 else self.back)
            + load
            + max(reserve, 0.2)
        )
        if not self.cushion or not receiving:
            return first
        # A faster start can leave too little time to retrieve and render
        # the next 16 + 7 ticks. At 1x audio ingress the next complete
        # window needs (39-listen)/25 s of source samples. Subtract the
        # first packet's 16 ticks of play time and retain a slower front
        # pass, receipt, transport and jitter margin for continuations.
        future = (23 - listen) / 25 - available + self.front + load + self.cushion
        return max(first, future)


@dataclass
class ReceiptGate:
    """Allow the earlier slot only after a full window of timely progress."""

    tick: int = 0
    at: float = 0.0
    length: int = 0

    def observe(self, tick, now, underrun=False):
        if underrun or tick < self.tick:
            self.length = 0
        if tick <= self.tick:
            return
        timely = tick - self.tick == 1 and 0 < now - self.at < 0.080
        self.length = min(16, self.length + 1) if timely and not underrun else 0
        self.tick = tick
        self.at = now

    def stable(self, now):
        return self.length == 16 and 0 <= now - self.at < 0.080


CUSHION = {"budget7": 0.0, "lead7": 0.0, "guard7": 0.33, "safe7": 0.43, "recent7": 0.43}


def configure(label, runner):
    if label == "stitch7":
        from .stitch import Opportunistic

        runner.optional_encoder = Opportunistic()
    if label in CUSHION:
        if runner.look != 7 or not runner.allow_replacement:
            raise ValueError("Budget profile requires the 16 + 7 scheduler")
        runner.forecast = Estimate(cushion=CUSHION[label])
        if label == "recent7":
            runner.receipt_gate = ReceiptGate()
    if label in ("lead7", "inset7", "guard7", "safe7", "recent7"):
        runner.max_listen = 8
