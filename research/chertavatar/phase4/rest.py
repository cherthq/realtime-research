"""Use previously delivered lip motion to decide on the next quiet-prompt read.

A smile that stays open does not, by itself, count as visible speech.
Each policy keeps its own past detections outside the model. Input and
conditioning masks belong to one serial call only.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

ARMS = ("fixed", "motion", "level")
LEVEL = 0.05
CHANGE = 0.025


@dataclass(frozen=True)
class Rest:
    mouth: tuple | None = None
    delta: float | None = None

    def active(self, method):
        if method not in ARMS:
            raise ValueError("Unknown pause control")
        return bool(
            method != "fixed"
            and self.mouth is not None
            and self.mouth[-1] >= LEVEL
            and (method == "level" or self.delta is not None and self.delta >= CHANGE)
        )

    @classmethod
    def after(cls, frames, locate):
        """Measure the final 120 ms. A lost observation cannot carry over."""
        if frames.shape != (16, 384, 512, 3) or frames.dtype != np.uint8:
            raise ValueError("Expected an unmirrored 16-frame half")
        current = locate(frames[-1])
        if current is None:
            return cls()
        x, y, width, gap = current
        if not (
            all(isfinite(n) for n in current)
            and 64 <= x < 448
            and 128 <= y < 352
            and 24 <= width <= 108
            and gap >= 0
        ):
            return cls()
        # Both policies perform the same measurements, even for a sustained
        # opening. No second landmark call when the first gate is closed.
        old = locate(frames[-4]) if gap >= LEVEL else None
        change = None
        if old is not None and all(isfinite(v) for v in old) and old[-1] >= 0:
            change = abs(gap - old[-1])
        return cls(tuple(current), change)


class Feedback:
    def __init__(self, locate):
        self.locate = locate
        self.states = {k: Rest() for k in ARMS}
        self.reports = []

    def render(self, renderer, original, method, pcm, epoch, profile):
        quiet = not np.any(pcm)
        state = self.states[method]
        layer = renderer.engine.interval_cue
        apply = quiet and state.active(method)
        if apply:
            layer.arm("nearRest", layer.materialize(state.mouth[:3]))
        else:
            layer.arm(None, None)
        frames = original(pcm, epoch, profile)
        self.reports.append(
            (
                method,
                quiet,
                renderer.active_profile,
                apply,
                state.mouth[-1] if state.mouth else None,
                state.delta,
            )
        )
        self.states[method] = (
            Rest.after(frames, self.locate) if quiet and method != "fixed" else Rest()
        )
        return frames

    def record(self, who, n):
        from collections import Counter

        import fixed as f

        calls = Counter()
        for name, quiet, profile, ask, gap, delta in self.reports:
            i = calls[name] - 2
            calls[name] += 1
            if i < 0:
                if quiet or ask or gap is not None:
                    raise ValueError("Warmup must finish outside silence")
                continue
            f.append(
                "actions.jsonl",
                {
                    "key": who,
                    "method": name,
                    "tick": 16 * i,
                    "quiet": bool(quiet),
                    "profile": profile,
                    "armed": bool(ask),
                    "gap": gap,
                    "delta": delta,
                },
            )
        if dict(calls) != dict.fromkeys(ARMS, 2 * (n + 1)):
            raise ValueError("Unexpected packet count")


def prime(backend, engine, condition):
    import fixed as f

    from phase3 import attentive
    from phase3.interval_cues import RegionCue
    from phase3.lip_attention import LipAudio

    LipAudio(backend).check_layout(backend)
    engine.interval_cue = RegionCue(backend.device, long_pause=True)
    engine.prime(backend, reclaim=True)
    bands = {"attendMiddle": attentive.BANDS["attendMiddle"]}
    proof, cost = f.timed(attentive.stage, backend, engine, condition, bands)
    engine.interval_cue.bind(engine.slots)
    f.write("listening.json", dict(proof, ms=cost))
