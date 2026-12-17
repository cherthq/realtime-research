"""Private offline exchange of the same rounded 48 kHz samples across runs.

Geometry is process-global. Each arrival is still resampled on the normal
path before MatchedPCM checks it against the cached samples. Neither run
waits for a packet from the future.
"""

import hashlib

import numpy as np


class Reference(list):
    """Read-only to the replay logic. Every source block must already exist."""

    def append(self, value):
        raise ValueError("Unexpected extra conversion")


def save(folder, banks):
    """One private file per trace. No pickled objects, no original caller PCM."""
    for key, frames in banks.items():
        if not key.isalnum() or not frames:
            raise ValueError("Expected a named nonempty trace")
        raw, converted = zip(*frames, strict=True)
        if any(x.dtype != np.int16 or x.ndim != 1 for x in converted):
            raise ValueError("Expected mono converted PCM16")
        with (folder / f"rounding-{key}.npz").open("xb") as target:
            np.savez(
                target,
                lengths=np.array([len(block) for block in raw], dtype=np.int64),
                hashes=np.array([hashlib.sha256(block).hexdigest() for block in raw]),
                sizes=np.array([len(x) for x in converted], dtype=np.int64),
                samples=np.concatenate(converted),
            )


def restore(folder, traces):
    banks = {}
    for key, trace in traces.items():
        if not key.isalnum():
            raise ValueError("Unknown trace")
        original = b"".join(raw for _, raw in trace.chunks)
        with np.load(folder / f"rounding-{key}.npz", allow_pickle=False) as data:
            n, hashes, s, k = (
                data[t] for t in ("lengths", "hashes", "sizes", "samples")
            )
        if (
            k.dtype != np.int16
            or k.ndim != 1
            or not len(k)
            or n.dtype != np.int64
            or n.ndim != 1
            or not n.size
            or s.dtype != np.int64
            or s.shape != n.shape
            or hashes.shape != n.shape
            or np.any(s < 0)
            or np.any(n != n[0])
            or n[0] <= 0
            or int(n[0]) * len(n) > len(original)
            or len(original) - int(n[0]) * len(n) >= n[0]
            or int(s.sum()) != len(k)
        ):
            raise ValueError("Changed PCM layout")
        width = int(n[0])
        frames = []
        for i, (h, x) in enumerate(
            zip(hashes, np.split(k, s.cumsum()[:-1]), strict=True)
        ):
            block = original[i * width : (i + 1) * width]
            if hashlib.sha256(block).hexdigest() != h:
                raise ValueError("Changed PCM block")
            frames.append((block, x))
        banks[key] = Reference(frames)
    return banks
