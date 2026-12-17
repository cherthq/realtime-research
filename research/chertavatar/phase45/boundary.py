"""Private replay of a whole-block boundary from a long trajectory.

Store only plain tensors and scalar values. No model parameters or activation
cache is saved. Reuse the independently reproduced, fixed sink at replay.
The display calibration has additional decoder state, so is excluded.
"""

import hashlib
import json
from dataclasses import asdict

import numpy as np


def save(root, i, h):
    import torch

    if h[4] is None or h[5] is None:
        raise ValueError("Need a continuous roll")
    if not i:
        (root / "history").mkdir()
    path = root / "history" / f"{i}.pt"
    # .contiguous() alone can still retain unneeded source storage.
    data = {
        "i": i,
        "position": int(h[0]),
        "chunk": int(h[1]),
        "rng": h[2].cpu(),
        "sound": torch.from_numpy(h[3].copy()),
        "previous": tuple(x.detach().to(device="cpu", copy=True) for x in h[5]),
        "cue": asdict(h[6]) if h[6] else None,
    }
    with path.open("xb") as out:
        torch.save(data, out)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root, i, log):
    import torch

    data = root / "history" / f"{i}.pt"
    if hashlib.sha256(data.read_bytes()).hexdigest() != log.get("before"):
        raise ValueError("Corrupt or unknown boundary")
    a = torch.load(data, weights_only=True, map_location="cpu")
    if (
        a["i"] != i
        or a["position"] != (89 + 32 * i) * 1920
        or a["sound"].numpy().dtype != np.int16
        or a["sound"].numel() != 32 * 1920
    ):
        raise ValueError("Unexpected position")
    return a


def restore(root, i, sink, log=None):
    from realtime.listening import ListeningCue

    if json.loads((root / "protocol.json").read_text()).get("style"):
        raise ValueError("A styled replay requires decoder context")
    if log is None:
        log = json.loads((root / "blocks.jsonl").read_text().splitlines()[i])
    a = load(root, i, log)
    return (
        a["position"],
        a["chunk"],
        a["rng"],
        a["sound"].numpy().copy(),
        sink,
        tuple(t.to(sink[0].device) for t in a["previous"]),
        ListeningCue(**a["cue"]) if a["cue"] else None,
    )
