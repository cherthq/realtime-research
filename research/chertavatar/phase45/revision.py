"""Rethink hidden features with new audio while keeping the first packet."""

from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from .sequence import FS
from .trajectory import POLICIES, Path


ARMS = ("plain", "recount", "renew", "combined")


def decisions(arm):
    if arm in POLICIES:
        return True, False
    if arm not in ARMS:
        raise ValueError("Unknown revision")
    return arm in ("renew", "combined"), arm in ("recount", "combined")


def incoming(before, observed, *, second):
    """The preview callback for a block decision must get only received PCM."""
    if before.shape != ((16 if second else 0) * FS,) or observed.shape != (23 * FS,):
        raise ValueError("Unexpected frontier")
    if before.dtype != np.int16 or observed.dtype != np.int16:
        raise ValueError("Expected unprocessed audio")
    return np.concatenate((before, observed[: 16 * FS]))


def pair(r, start, x, i, arm):
    import fixed as f
    import torch

    renew, recount = decisions(arm)
    r.restore(start)
    if r.step != 16 or r.look != 7 or len(start.pcm) or start.kv:
        raise ValueError("A new block must start from a committed boundary")
    route = Path(arm) if arm in POLICIES else None
    control = r.b.listening
    attend, choose = r.attention, control.preview
    seen = []

    def refresh(b, prior, size, saved, stop):
        if (
            size != 16
            or len(prior.pcm) != 16 * FS
            or prior.cache is not None
            or prior.kv
        ):
            raise ValueError("Invalid renewal")
        # Only the attention path is allowed to reconsider the first positions.
        # The worker has already filled the audio buffer using the original
        # prefix. WindowRenderer still restores its two real latent prefixes.
        scratch = replace(prior, pcm=prior.pcm[:0], latents=None)
        return attend(b, scratch, size, saved, stop)

    def packet(side):
        offset = (32 * i + 16 * side) * FS
        observed = x[offset : offset + 23 * FS]
        block = incoming(r.cursor.pcm, observed, second=bool(side))
        if side and renew:
            r.cursor = replace(r.cursor, kv=None, cache=None)
        if side and recount:
            r.cursor = replace(r.cursor, state=start.state)

        def preview(audio):
            if side and recount:
                audio = replace(audio, pcm=block, valid_samples=len(block))
            cue = choose(audio)
            seen.append(
                dict(
                    profile=cue.profile,
                    count=cue.speech_chunks,
                    cue_ticks=audio.valid_samples // FS,
                    available=len(block) // FS + 7,
                )
            )
            return cue

        with (
            route.sampling(side, r.cursor) if route is not None else nullcontext(),
            patch.object(control, "preview", preview),
            patch.object(r, "attention", refresh if side and renew else attend),
        ):
            result = r.render(observed, 2, None)
        if len(seen) != side + 1 or r.active_profile != seen[-1]["profile"]:
            raise ValueError("Changed active cue")
        return result

    images, one = f.timed(packet, 0)
    if r.cursor.position != start.position + 16 * FS or not np.array_equal(
        r.cursor.pcm, x[i * 32 * FS : (32 * i + 16) * FS]
    ):
        raise ValueError("Wrong first packet")
    frozen = tuple(t.clone() for t in r.cursor.latents)
    front = f.hasharr(images)
    tail, two = f.timed(packet, 1)
    if (
        front != f.hasharr(images)
        or r.cursor.position != start.position + 32 * FS
        or r.cursor.kv
        or not np.array_equal(r.cursor.state[3], x[i * 32 * FS : (i + 1) * 32 * FS])
    ):
        raise ValueError("Changed committed packet")
    for z, prefix in zip(r.cursor.state[5], frozen, strict=True):
        if not torch.equal(z[:, :, : prefix.shape[2]], prefix):
            raise ValueError("Changed committed latent")
    if route is not None:
        seen[1].update(constrained=route.proof())
    seen[0].update(frame=front, protected=True)
    return np.concatenate((images, tail)), one, two, seen
