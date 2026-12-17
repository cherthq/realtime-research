"""Revisit the speaking boost on quarter-block commits without changing the prompt."""

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from unittest.mock import patch
from weakref import ref

import numpy as np

TRIALS = {"qdouble": ("duration8",), "qgroup": ("grouped8",)}
LABELS = ("quiet", "onset", "speaking")


def choose(arm, ordinary, prior, pcm, epoch, tick):
    if arm not in TRIALS or pcm.shape != (15 * 1920,) or tick not in (0, 8, 16, 24):
        raise ValueError("Unknown quarter decision")
    if prior is not None and prior.epoch != epoch:
        prior = None
    old = 0 if prior is None else prior.speech_chunks
    heard = bool(np.any(np.abs(pcm[: 8 * 1920].astype(np.int32)) > 2))
    if ordinary.epoch != epoch or ordinary.speech_chunks != (old + 1 if heard else 0):
        raise ValueError("Unexpected incoming cue or signal")
    if arm == "qdouble":
        n = ordinary.speech_chunks
        limit = 4
    else:
        limit = 2
        if tick % 16 == 0:
            # Seven ticks of the following quarter have already arrived.
            n = (
                old + 1
                if heard or np.any(np.abs(pcm[8 * 1920 :].astype(np.int32)) > 2)
                else 0
            )
        else:
            # Carry the first decision, but release if speech starts in the last tick.
            n = old or int(heard)
    profile = "quiet" if not n else "onset" if n <= limit else "speaking"
    return replace(ordinary, profile=profile, speech_chunks=n)


def render(owner, arm, records, key, pcm, epoch, profile, **kwargs):
    r = owner()
    if r is None or profile is not None or r.step != 8 or r.look != 7:
        raise ValueError("Expected automatic quarter decisions")
    control = r.b.listening
    preview = control.preview
    tick = len(r.cursor.pcm) // 1920
    calls = []

    def decision(audio):
        native = preview(audio)
        result = choose(arm, native, control.current, pcm, epoch, tick)
        calls.append(
            (
                LABELS.index(native.profile),
                LABELS.index(result.profile),
                result.speech_chunks,
            )
        )
        return result

    with patch.object(control, "preview", decision):
        result = type(r).render(r, pcm, epoch, None, **kwargs)
    (row,) = calls
    if key is not None:
        values = records[key]
        if tick != (len(values) % 4) * 8 or r.active_profile != LABELS[row[1]]:
            raise ValueError("Prompt lost at checkpoint")
        values.append(row)
    return result


def study(job):
    from .provisional import Rolling

    class Sized(Rolling):
        def __init__(self):
            super().__init__("qreach")
            self.methods = TRIALS[job]
            self.records = {}
            self.active = None

        @contextmanager
        def paired(self, b, d, arm, h, anchor):
            import fixed as f

            k = (d["key"], d["shift"])
            if k in self.records or self.active is not None:
                raise RuntimeError("Repeated start")
            self.records[k] = []
            self.active = k
            try:
                with super().paired(b, d, arm, h, anchor) as pair:
                    yield pair
            finally:
                self.active = None
            f.append(
                "decisions.jsonl",
                {"key": k[0], "shift": k[1], "records": self.records[k]},
            )

        def configure(self, runner, arm):
            super().configure(runner, arm)
            runner.render = partial(render, ref(runner), job, self.records, self.active)

    return Sized()
