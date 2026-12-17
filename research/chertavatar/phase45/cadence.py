"""Change the speaking profile clock separately from the 16+7 sound window."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np

from .sequence import FS
from . import foresight

ARMS = ("plain", "brief", "timed", "grouped", "oracle")
RELEASE = ("expand", "paired")
ALL = ARMS + foresight.CAUSAL + foresight.OFFLINE + RELEASE


def active(samples):
    if samples.dtype != np.int16 or samples.ndim != 1:
        raise ValueError("Need signed mono PCM")
    return bool(np.any(np.abs(samples.astype(np.int32)) > 2))


def decide(arm, old, ordinary, pcm, side, whole=None):
    if old is not None and old.epoch != ordinary.epoch:
        old = None
    n = old.speech_chunks if old else 0
    if side not in (0, 1) or arm not in ARMS or pcm.shape != (23 * FS,):
        raise ValueError("Unknown cue comparison")
    heard = active(pcm[: 16 * FS])
    if ordinary.speech_chunks != (n + 1 if heard else 0):
        raise ValueError("Unexpected cue state")
    if arm == "plain":
        return ordinary
    if (arm == "oracle") != (whole is not None):
        raise ValueError("Only the offline arm can use extra activity")
    if arm == "oracle":
        count = n if side else (n + 1 if whole else 0)
    elif arm == "grouped" and side:
        count = n or int(heard)
    else:
        count = ordinary.speech_chunks
    limit = {"brief": 1, "timed": 4}.get(arm, 2)
    profile = "quiet" if not count else "onset" if count <= limit else "speaking"
    return replace(ordinary, profile=profile, speech_chunks=count)


def pair(r, previous, x, i, arm):
    import fixed as f

    r.restore(previous)
    control = r.b.listening
    choose = control.preview
    if arm not in ALL or r.look != 7 or r.step != 16:
        raise ValueError("Unknown trial or unexpected window")
    cue = "oracle" if arm == "complete" else arm if arm in ARMS else "plain"
    if arm == "paired":
        cue = "grouped"
    flag = active(x[i * 32 * FS : (i + 1) * 32 * FS]) if cue == "oracle" else None
    log = []

    def packet(j):
        t = (32 * i + 16 * j) * FS
        visual = foresight.support(x, t, j, arm)
        pcm = visual[: 23 * FS]

        def preview(audio):
            original = choose(audio)
            candidate = decide(cue, control.current, original, pcm, j, flag)
            log.append(dict(profile=candidate.profile, count=candidate.speech_chunks))
            return candidate

        with (
            patch.object(control, "preview", preview),
            patch.object(r, "look", len(visual) // FS - 16),
        ):
            if j or arm not in RELEASE:
                y = r.render(visual, 2, None)
            else:
                from .arrival import Arrivals
                from .update import Progressive

                released = Arrivals("expand", 0, lambda n: x[t : t + n * FS])
                p = Progressive(r.b, released)
                y = p.render(r, pcm)
                log[-1].update(
                    ticks=released.offsets, elapsed=released.elapsed, updates=p.updated
                )
        if not j and not np.array_equal(r.cursor.pcm, pcm[: 16 * FS]):
            raise ValueError("Unexpected audio at commitment")
        if (
            len(log) != j + 1
            or r.active_profile != log[-1]["profile"]
            or r.cursor.position != (f.START + 32 * i + 16 * (j + 1)) * FS
        ):
            raise ValueError("Missed cue or timestamp")
        return y

    front, one = f.timed(packet, 0)
    back, two = f.timed(packet, 1)
    if r.cursor.kv or not np.array_equal(
        r.cursor.state[3], x[32 * i * FS : 32 * (i + 1) * FS]
    ):
        raise ValueError("Incomplete audio or checkpoint")
    return np.concatenate((front, back)), one, two, log
