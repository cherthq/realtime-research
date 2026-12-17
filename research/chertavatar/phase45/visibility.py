"""Exclude uncommitted acoustic positions from a prefix's attention read.

The model can still use the normal provisional visual queries and all received
waveform samples. Only the key/value *read* is shortened here. History queries
and the entire suffix keep their original read. No changes to the cached row
count, random draws, decoder times or the audible PCM.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

# (audio self-attention, video reads audio). Negative = historical deletion.
ARMS = {
    "plain": (0.0, 0.0),
    "visible": (0.0, 1.0),
    "partial": (0.0, 0.5),
    "sounds": (1.0, 0.0),
    "both": (1.0, 1.0),
    "old": (0.0, -1.0),
    "bothold": (-1.0, -1.0),
    "gentle": (0.125, 0.0),
    "quarter": (0.25, 0.0),
    "mid": (0.375, 0.0),
    "ahalf": (0.5, 0.0),
    "displaced": (-0.25, 0.0),
    "strongold": (-0.5, 0.0),
}


def part(q_count, branch):
    """Only current positions on the front evaluation. 16 or 384 is a suffix."""
    n = {1: 32, 2: 768}[branch]
    if q_count == n // 2:
        return None
    if q_count not in (n, 3 * n):
        raise ValueError(f"Unexpected query size {q_count} for branch {branch}")
    return q_count - n


def visible(k, historical):
    """Inputs have already been rotary encoded in the unmodified positions."""
    import torch

    if k.shape[1] != 96:
        raise ValueError("Expected 64 sound history and 32 current keys")
    if historical:
        return torch.cat((k[:, :48], k[:, 64:]), 1)
    return k[:, :80]


def attend(fn, q, k, v, heads, mask, start, weight, fixed):
    """The original softmax also remains the exact reference for a half read."""
    import torch

    if mask is not None or k.shape[1] != 96 or v.shape[1] != 96:
        raise ValueError("Expected unmasked frozen-worker cross attention")
    if fixed == 0.0:
        return fn(q, k, v, heads, mask)

    def read(prior):
        return fn(q[:, start:], visible(k, prior), visible(v, prior), heads, None)

    if fixed in (1.0, -1.0) and not start:
        return read(fixed < 0.0)
    original = fn(q, k, v, heads, mask)
    current = original[:, start:]
    if fixed is None:
        changed = read(False)
        old = read(True)
        target = torch.where(weight < 0, old, changed)
        fraction = weight.abs()
        blend = torch.lerp(current.float(), target.float(), fraction).to(current.dtype)
        y = torch.where(
            weight == 0.0, current, torch.where(fraction == 1.0, target, blend)
        )
    elif abs(fixed) < 1.0:
        y = torch.lerp(
            current.float(), read(fixed < 0.0).float(), abs(fixed)
        ).to(current.dtype)
    else:
        y = read(fixed < 0.0)
    return torch.cat((original[:, :start], y), 1) if start else y


class Visibility:
    def __init__(self, device, single=None):
        import torch

        self.single = single
        self.weights = {
            name: torch.tensor(values, device=device) for name, values in ARMS.items()
        }
        self.level = self.weights["plain"].clone()
        self.count = Counter()

    @contextmanager
    def bind(self, g):
        """Bind the kernel inside window_attention, after K/V snapshots."""
        import history

        original = history.install
        if list(history.MAP) != ["vv", "aa", "va", "av"]:
            raise ValueError("Projection order changed")

        def setup(model, wrap):
            def mapped(fn, n, index):
                branch = index % 4
                if branch not in (1, 2):
                    return wrap(fn, n, index)

                def kernel(q, k, v, heads, mask=None):
                    start = part(q.shape[1], branch)
                    if start is None:
                        return fn(q, k, v, heads, mask)
                    if g.capturing:
                        self.count[index] += 1
                    weight = self.level[branch - 1]
                    static = ARMS[self.single][branch - 1] if self.single else None
                    return attend(fn, q, k, v, heads, mask, start, weight, static)

                return wrap(kernel, n, index)

            return original(model, mapped)

        with patch.object(history, "install", setup):
            yield
        if len(self.count) != 96 or set(self.count.values()) != {4}:
            raise ValueError(f"Missing prefix attention paths {self.count}")
        g.visibility = self

    def pair(self, r, previous, x, i, arm):
        from .timing import pair

        if self.single and self.single != arm:
            raise ValueError("Mixed arms in a single-policy experiment")
        self.level.copy_(self.weights[arm])
        y, a, b, meta = pair(r, previous, x, i, "plain")
        return y, a, b, dict(meta, visibility=arm, single=self.single)
