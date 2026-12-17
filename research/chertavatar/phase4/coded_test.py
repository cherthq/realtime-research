"""Counterfactual retry on one fixed 13-packet transcript; no output mutation."""

import hashlib
from functools import partial

import numpy as np

from phase3.cadence import packet


def branch(items, counts, at, consume):
    from .codec_fork import encode_all
    from .video_check import keyframe

    c = dict.fromkeys(counts, 1)
    if consume:
        c[at] = 2
    named = []
    frames = encode_all(items, c, partial(packet, span=4))
    for t, f in items:
        coded = b"".join(frames[t : t + len(f)])
        named.append(hashlib.sha256(coded).hexdigest())
    return named, keyframe(frames[at])


def watch(label, runner):
    """Score only after all delivery, abort and clock observations."""
    from .rewind import watch as capture

    capture(runner, 1000)
    w = runner.worker
    audit = w.score_wire.__self__
    original = w.score_wire

    def extra(worker):
        items = list(audit.items)
        counts = audit.counts.copy()
        result = original(worker)
        slot = next(b["start"] for b in worker.blocks if b["speechSamples"])
        if slot != 169:
            return {**result, "onset": slot}
        first, i = branch(items, counts, slot, False)
        other, j = branch(items, counts, slot, True)
        return {
            **result,
            "onset": slot,
            "baseline": first,
            "retry": other,
            "keyframes": [i, j],
            "observed_attempts": counts[slot],
            "full_rgb": hashlib.sha256(
                b"".join(
                    memoryview(np.ascontiguousarray(f)).cast("B") for _, f in items
                )
            ).hexdigest(),
        }

    w.score_wire = extra
