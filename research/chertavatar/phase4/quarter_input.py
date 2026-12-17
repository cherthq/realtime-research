"""Bound accumulated audio separately at each checkpoint."""

from weakref import ref

import numpy as np

BUDGETS = {
    "rolling8": (7, 7, 7, 7),
    "middle8": (7, 9, 9, 7),
    "startMore": (11, 7, 7, 7),
    "middleMore": (11, 13, 13, 7),
    "halfRight": (15, 7, 15, 7),
}


def check_budget(limits):
    if len(limits) != 4 or min(limits) < 0:
        raise ValueError("Expected nonnegative, bounded quarter lookahead")
    edges = np.arange(8, 40, 8) + np.array(limits)
    if edges[-1] != 39 or np.any(np.diff(edges) < 0):
        raise ValueError("Incremental reads must end at the native right edge")


TRIALS = {
    "qmiddle": ("middle8",),
    "qfirst": ("startMore",),
    "qfurther": ("middleMore",),
    "qright": ("halfRight",),
}


REPEAT = {"qagain": TRIALS["qfirst"]}
FRESH = {"cuefresh": ("joint",), **REPEAT}
# At +2 each of the eight sources ends one complete block sooner. This
# length is fixed by the recording, not inferred from how much ran.
REPEAT_TICKS = {2: 128, 10: 160, 19: 160, 30: 160}
REPEAT_BLOCKS = 8 * sum(REPEAT_TICKS.values()) // 32


def attach(runner, limits, reads):
    """Keep lookahead in step with a saved prefix, even after rollback."""
    check_budget(limits)
    if runner.step != 8 or runner.look != 7 or len(reads) != 4:
        raise ValueError("Expected a new eight-tick clock")
    owner = ref(runner)

    def phase():
        i, rest = divmod(len(owner().cursor.pcm), 8 * 1920)
        if rest or not 0 <= i < 4:
            raise ValueError("Invalid committed PCM prefix")
        return i

    def restore(checkpoint):
        r = owner()
        type(r).restore(r, checkpoint)
        r.look = limits[phase()]

    def step(pcm, *args, **kwargs):
        r = owner()
        i = phase()
        if r.look != limits[i] or pcm.shape != ((8 + limits[i]) * 1920,):
            raise ValueError("Unexpected signal extent at checkpoint")
        rgb = type(r).render(r, pcm, *args, **kwargs)
        if phase() != (i + 1) % 4:
            raise ValueError("Renderer did not commit one quarter")
        reads[i] += 1
        r.look = limits[(i + 1) % 4]
        return rgb

    runner.look = limits[phase()]
    runner.restore = restore
    runner.render = step


def study(job):
    from .provisional import Rolling

    class Budget(Rolling):
        def __init__(self):
            super().__init__("qreach")
            self.methods = (TRIALS | REPEAT)[job]
            self.looks = BUDGETS[self.methods[0]]
            check_budget(self.looks)
            self.reads = [0] * 4

        def configure(self, runner, arm):
            super().configure(runner, arm)
            attach(runner, self.looks, self.reads)

        def verify(self):
            blocks = REPEAT_BLOCKS if job in REPEAT else 160
            if self.reads != [blocks + 1] * 4:
                raise ValueError("Missing warm-up or quarter record")
            return {**super().verify(), "looks": self.looks, "reads": self.reads}

    return Budget()
