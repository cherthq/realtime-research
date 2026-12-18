"""Causal band-pass variation of two visual codes with decoder-specific history."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Rule:
    fast: float
    gain: float
    away: bool = False
    carry: bool = True


ELIGIBLE = ("wave25", "wave50", "slow25", "slow50")
SWAY = {
    "identity": Rule(0.72, 0),
    "wave25": Rule(0.72, 0.25),
    "wave50": Rule(0.72, 0.50),
    "slow25": Rule(0.50, 0.25),
    "slow50": Rule(0.50, 0.50),
    "waveaway": Rule(0.72, 0.50, True),
    "waveneg": Rule(0.72, -0.50),
    "slowaway": Rule(0.50, 0.50, True),
    "slowneg": Rule(0.50, -0.50),
    "rawprefix": Rule(0.72, 0.50, carry=False),
}
CONTROLS = {
    "wave25away": Rule(0.72, 0.25, True),
    "wave25neg": Rule(0.72, -0.25),
    "slow25away": Rule(0.50, 0.25, True),
    "slow25neg": Rule(0.50, -0.25),
}
METHODS = {**SWAY, **CONTROLS}


@dataclass(frozen=True)
class State:
    arm: str
    start: int
    fast: object
    slow: object
    history: object


def change(x, fast, slow, mask, rule):
    # Operate in fp32 at a time step of 0.32 s. No normalizations across time.
    fast = fast + rule.fast * (x - fast)
    slow = slow + 0.16 * (x - slow)
    delta = fast - slow
    mean = (delta * mask).sum((-2, -1), keepdim=True) / mask.sum().clamp_min(1e-6)
    residual = (delta - mean) * mask * rule.gain
    spatial = x - x.mean((-2, -1), keepdim=True)
    size = residual.square().mean().clamp_min(1e-12)
    cap = 0.05**2 * spatial.square().mean()
    alpha = (cap / size).clamp(0.0, 1.0).sqrt()
    return fast, slow, residual * alpha


def adjust(z, start, mask, arm, previous=None):
    """Derive an immutable candidate. Only the caller can commit the state."""
    if start not in (0, 16) or z.shape != (1, 128, 8, 12, 16) or mask.shape != (12, 16):
        raise ValueError("Invalid packet")
    rule = METHODS[arm]
    if rule.away:
        mask = mask.flip(0)
    count = 4 + start // 8
    out = z.clone()
    if previous is None:
        if start:
            raise ValueError("Missing display history")
        fast = slow = z[0, :, :4].float().mean(1)
    else:
        if previous.arm != arm or previous.start != start:
            raise ValueError("Wrong display state")
        fast, slow = previous.fast, previous.slow
        if rule.carry:
            out[0, :, :count].copy_(previous.history[:, -count:])
    for t in (count, count + 1):
        x = z[0, :, t].float()
        fast, slow, edit = change(x, fast, slow, mask, rule)
        out[0, :, t].copy_(x + edit)
    state = State(arm, 16 - start, fast, slow, out[0, :, count - 4 : count + 2].clone())
    return out, state


class DisplayMemory:
    """Keep motion state with a single published cursor. Rollbacks restore both."""

    def render(self, observed, epoch, profile, *, idle_pair=False, stop=None):
        if idle_pair:
            if getattr(self, "name", "") in METHODS or any(
                name in METHODS for name in getattr(self, "order", ())
            ):
                raise ValueError("Issue one decoder packet at a time")
            return super().render(observed, epoch, profile, idle_pair=True, stop=stop)
        prior = self.cursor
        self.updates = {}
        try:
            y = super().render(observed, epoch, profile, stop=stop)
            if self.updates:
                self.cursor = replace(self.cursor, decoder_context=self.updates)
            return y
        except BaseException:
            if self.cursor is not prior:
                self.restore(prior)
            raise
        finally:
            self.updates = None

    def filter(self, z, start, name):
        from .motion import vary

        if name not in METHODS:
            return vary(z, start, self.mask, name, self.initial)
        if name in self.updates:
            raise ValueError("Repeated arm")
        states = self.cursor.decoder_context or {}
        y, state = adjust(z, start, self.mask, name, states.get(name))
        self.updates[name] = state
        return y
