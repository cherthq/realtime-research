"""Try at most one alternative decode before releasing a new 16-tick packet."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from .exposure import Rule, compute, norm
from .gamut import LOCAL

PREVIEW = {"double": 0, "inspect80": 0.8, "inspect68": 0.68, "rotated80": 0.8}


LIMITS = {"limit_mean": "mean", "limit_spread": "spread", "limit_shift": "rotate"}

METHODS = (*PREVIEW, *LIMITS, *LOCAL)


def retry(name, risk, outside):
    if name in LIMITS:
        return outside > 0
    return name == "double" or risk * PREVIEW[name] > 1


def score(trace, base):
    a = np.asarray(trace, dtype=float) / base
    if a.shape != (16,) or not np.isfinite(a).all() or min(a) < 0 or base < 1:
        raise ValueError("Wrong exposure grid")
    return (
        float(max(a.max(), 1 / max(a.min(), 1e-6))),
        int((np.abs(np.diff(a)) > 0.15).sum()),
        int(((a < 0.5) | (a > 1.5)).sum()),
    )


def prefer(old, new):
    return new[0] <= 0.98 * old[0] and new[1] <= old[1] and new[2] <= old[2]


def exposure(frames, base):
    return score(frames[:, 2::6, 2::6].float().mean((1, 2, 3)).cpu().numpy(), base)


def replace(block, source, name):
    """The first and second packets have disjoint editable pairs of clean codes."""
    x = block[0].permute(1, 2, 3, 0).reshape(2, 192, 128)
    rule = Rule(
        0, 0.01, 3, LIMITS.get(name, "rotate" if name == "rotated80" else "mean")
    )
    y = compute(x, x[:1], source, rule)[0]
    return y.reshape(1, 2, 12, 16, 128).permute(0, 4, 1, 2, 3)


def commit(current, sl, proposal):
    """Convert the decoder's 4-history + 4-current indices to the current record."""
    if (
        tuple(current.shape) != (1, 128, 4, 12, 16)
        or tuple(proposal.shape) != (1, 128, 2, 12, 16)
        or sl not in (slice(4, 6), slice(6, 8))
    ):
        raise ValueError("Out-of-bounds correction")
    current[:, :, sl.start - 4 : sl.stop - 4].copy_(proposal)


class Inspect:
    """Single stream research hook on the raw serial split, with no persistent cache."""

    def __init__(self, opening, frames, name):
        if frames.shape != (8, 384, 512, 3) or frames.dtype != np.uint8:
            raise ValueError("Missing opening")
        self.level = float(np.median(frames[:, 2::6, 2::6].mean((1, 2, 3))))
        if self.level < 1:
            raise ValueError("Invalid opening level")
        self.source = norm(opening)
        self.name = name
        if name not in METHODS:
            raise ValueError("Invalid preview method")
        self.selective = None
        if name in LOCAL:
            from .gamut import Local

            self.selective = Local(opening, frames, name)
        self.reset(None)

    def reset(self, _):
        self.pending = None
        self.log = []

    def info(self):
        count = sum(row["accepted"] for row in self.log)
        return dict(
            actions=2 * count,
            strength=float(count),
            score=max(row["risk"] for row in self.log),
            attempts=sum(row["tried"] for row in self.log),
            decisions=self.log.copy(),
            level=self.level,
        )

    @contextmanager
    def during(self, split, packet=None):
        """Within one measured call pair the readback with its accepted codes."""
        import fixed as f
        import torch
        from phase3.engine import Renderer

        if not split or packet not in (None, 0, 1):
            raise ValueError("Expected split")
        decode = Renderer.decode_window
        original = f.gen

        def generate(b, audio):
            count = len(self.log)
            result = original(b, audio)
            if len(self.log) != count + 1:
                raise AssertionError("Missed or repeated preview")
            if self.pending is not None:
                sl, proposal = self.pending
                commit(b.previous[0], sl, proposal)
                self.pending = None
            return result

        def preview(r, decoder, z, start, end, *args, **kw):
            # A zero-valued prefix takes a wider decode path. Inspect its left 16 only.
            pos = (packet or 0) + len(self.log)
            if (
                r.trim
                or r.step != 16
                or pos > 1
                or start != 16 * pos
                or z.shape != (1, 128, 8, 12, 16)
                or end not in (start + 16, 32)
                or self.pending is not None
            ):
                raise ValueError("Invalid packet ownership")
            generator = kw["generator"]
            before = generator.get_state().clone()
            frames = torch.cat(list(decode(r, decoder, z, start, end, *args, **kw)))
            current = frames[-32:][start : start + 16]
            if current.shape != (16, 384, 512, 3) or frames.dtype != torch.uint8:
                raise ValueError("Wrong pixels")
            first = exposure(current, self.level)
            mask = None
            if self.selective is None:
                tried = retry(self.name, first[0], first[2])
            else:
                mask = self.selective.detect(current)
                tried = mask is not None
            row = dict(
                start=start,
                risk=first[0],
                outside=first[2],
                tried=int(tried),
                accepted=0,
            )
            self.log.append(row)
            if tried:
                # This branch can only read the decoder inputs already used.
                candidate = z.clone()
                sl = slice(4 + pos * 2, 6 + pos * 2)
                if self.selective is not None:
                    candidate[:, :, sl].copy_(self.selective.change(z[:, :, sl], mask))
                elif self.name != "double":
                    candidate[:, :, sl].copy_(
                        replace(z[:, :, sl], self.source, self.name)
                    )
                alternate = torch.Generator(device=generator.device)
                alternate.set_state(before)
                extra = {**kw, "generator": alternate}
                alt = torch.cat(
                    list(decode(r, decoder, candidate, start, end, *args, **extra))
                )
                if not torch.equal(alternate.get_state(), generator.get_state()):
                    raise ValueError("Re-decode drew a different number of samples")
                if self.name == "double":
                    if not torch.equal(alt, frames):
                        raise ValueError("A decoder replay changed the pixels")
                else:
                    region = alt[-32:][start : start + 16]
                    second = exposure(region, self.level)
                    row["new"] = second[0]
                    ok = (
                        self.selective.accept(current, region, mask, first, second, row)
                        if self.selective is not None
                        else prefer(first, second)
                    )
                    if ok and not (region[:-1] == region[1:]).all(dim=(1, 2, 3)).any():
                        row["accepted"] = 1
                        self.pending = sl, candidate[:, :, sl].clone()
                        frames = alt
            yield frames

        with (
            patch.object(f, "gen", generate),
            patch.object(Renderer, "decode_window", preview),
        ):
            yield
        if self.pending is not None or len(self.log) != (2 if packet is None else 1):
            raise ValueError("Unfinished preview")
