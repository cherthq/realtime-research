"""Score paired interventions with a reference brightness frozen before the event."""

from itertools import groupby

import numpy as np

from .intervals import rnd
from .rescue import read
from .stability import deviations


def score(batch, origin):
    ticks = np.asarray([r["light"] for r in batch], float)
    delta = np.asarray([r["move"] for r in batch], float).ravel()
    edit = np.asarray([r["actions"] for r in batch], int)
    same = np.asarray([r["exact"] for r in batch], int)
    if (
        ticks.shape != (len(batch), 32)
        or len(delta) != len(batch) * 32
        or delta[0] != 0
        or not np.isfinite(delta).all()
        or delta.min() < 0
        or delta.max() > 255
        or edit.min() < 0
        or not np.isin(same, [0, 1]).all()
        or np.any((np.cumsum(edit) == 0) & (same == 0))
    ):
        raise ValueError("Invalid replay")
    anchor = batch[0]["start"]
    result = deviations(ticks, origin)
    return {
        "arm": batch[0]["arm"],
        "boundary": anchor,
        "blocks": len(batch),
        "matched": int(same.sum()),
        "acted": int((edit > 0).sum()),
        "codes": int(edit.sum()),
        "first_action": int(anchor + np.argmax(edit > 0)) if edit.any() else "",
        "weight": rnd(sum(r["strength"] for r in batch)),
        "peak_ratio": rnd(max(r["score"] for r in batch)),
        **result,
        "mae50": rnd(np.median(delta[1:])),
        "mae95": rnd(np.percentile(delta[1:], 95)),
        "mae_max": rnd(np.max(delta)),
        "repeated_pairs": int(np.sum(delta[1:] == 0)),
        "ms50": rnd(np.median([r["ms"] for r in batch])),
    }


def paired(root, jobs):
    for job in jobs:
        cfg, rows = read(root / job)

        def key(r):
            return r["start"], r["arm"]

        for (_, arm), group in groupby(sorted(rows, key=key), key=key):
            row = score(sorted(group, key=lambda r: r["i"]), cfg["origin"])
            if arm == "plain" and (row["acted"] or row["matched"] != row["blocks"]):
                raise ValueError("Control differs from original")
            yield {"job": job, "source": cfg["source"], "mode": cfg["mode"], **row}
