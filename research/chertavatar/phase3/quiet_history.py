"""Optional long-silence interventions. State travels with its own branch.

The slot manager knows only the past and the ordinary 16+7 audio input.
It never consumes the benchmark's silence annotations. The visual sink is
held fixed across halves. The immediately prior motion is never replaced.
"""

from dataclasses import dataclass, replace

import numpy as np

MIX = {"hold20": 0.20, "hold50": 0.50}
VIEWS = ("project", "settle", "above")
REGISTERED = ("fixed", "gentle", "follow", "trigger")
READOUTS = VIEWS + REGISTERED
WARM = 6  # Six silent 16-tick calls before using a recent idle reference.


@dataclass(frozen=True)
class QuietHistory:
    consecutive: int = 0
    idle: object = None

    def advance(self, current, cursor, sink, variant, profiles):
        """Plan a branch. Caller commits the returned history only on success."""
        if current.ndim != 2 or current.shape[0] != 23 or current.dtype != np.int16:
            raise ValueError("Need the current PCM budget")
        if variant not in {"balance", *MIX, *profiles}:
            raise ValueError("Unknown intervention")
        if cursor.state[4] is None or cursor.state[5] is None:
            raise ValueError("Requires warm video history")
        fresh = not len(cursor.pcm)
        apply = not np.any(current) and self.consecutive >= WARM
        idle = self.idle if not np.any(current) else None
        if apply and fresh and idle is None:
            # Only a committed block may become the anchor. The cache owns
            # a clone already. It is never overwritten or sent as a frame.
            idle = cursor.state[5][0]
        weight = MIX.get(variant, 0.0) if apply else 0.0
        updated = cursor
        if fresh:
            source = sink
            if weight:
                import torch

                source = (torch.lerp(sink[0], idle, weight), sink[1])
            saved = cursor.state
            updated = replace(cursor, state=(*saved[:4], source, *saved[5:]))
        name = variant if apply and variant in profiles else "quiet"
        count = self.consecutive + 1 if not np.any(current[:16]) else 0
        return (
            QuietHistory(count, idle),
            updated,
            name,
            bool(fresh and weight or name != "quiet"),
        )
