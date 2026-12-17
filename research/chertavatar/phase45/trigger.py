"""Finite-duration eligibility for a causal correction of the current code.

No training, future code or CPU synchronization at dispatch. The integer
belongs to a checkpoint and the proposal does not mutate earlier timers.
"""

from weakref import ref

from .exposure import Guard, compute

HOLDS = {"pulse": 0, "keep4": 4, "keep8": 8, "keep16": 16}
ARMS = ("plain", "weak", *HOLDS)


def eligibility(scores, timer, length):
    import torch

    if scores.ndim != 1 or not len(scores) or timer.ndim or length < 0:
        raise ValueError("Invalid eligibility state")
    tick = torch.arange(len(scores), device=scores.device, dtype=torch.int32)
    # Each trigger permits itself plus 'length' subsequent codes. A scalar
    # from the prior packet represents the same exclusive end on this axis.
    bound = torch.where(scores >= 0.35, tick + length + 1, timer)
    until = torch.cummax(bound, dim=0).values
    return tick < until, (until[-1] - len(scores)).clamp_min(0)


class Timed(Guard):
    def __init__(self, anchor, name):
        import torch

        super().__init__(anchor, "weak")
        self.name = name
        self.remaining = torch.zeros((), device=anchor.device, dtype=torch.int32)

    def __call__(self, step, part, x):
        import torch

        if step != 3:
            return None
        y, d, w = compute(x, self.previous, self.source, self.policy)
        use, self.remaining = eligibility(d, self.remaining, HOLDS[self.name])
        self.values.append((d, w * use))
        return torch.where(use[:, None, None], y, x)


class Archive:
    """Short-lived side table for the offline branch-replacement test.

    Checkpoint is an unhashable frozen dataclass. Use object identity with a
    weak reference so no CUDA buffers or stale cursors remain here.
    """

    def __init__(self):
        self.store = {}

    def remember(self, cursor, value):
        key = id(cursor)

        def drop(handle):
            pair = self.store.get(key)
            if pair and pair[0] is handle:
                self.store.pop(key)

        self.store[key] = (ref(cursor, drop), value)

    def at(self, cursor):
        record = self.store.get(id(cursor))
        if record is None or record[0]() is not cursor:
            raise ValueError("Missing interruption timer")
        return record[1]
