"""Where does movement during an edited 8-tick suffix come from?

Repeat a full-width speech block and its stored cut response first. Two
controls change only the branch width or the release prompt. Test the
boundary velocity without using any speculative picture as a target.
"""

import json
from contextlib import nullcontext
from functools import partial

import fixed as f
import numpy as np
import torch
from inputs import ROOT
from video_codec import encode

from phase3.engine import Renderer

from . import suffix_anchor
from .cut import FS, Intercept
from .cut_trial import after, coded
from .tangent import (
    CONFIRM,
    TRAJECTORY,
    match,
    penalty,
    preserve_lips,
    regularize,
    slope_curve,
    strategy,
)


class Derivative:
    previous = None
    amount = None

    def adjust(self, prior, features, decoder):
        super().adjust(prior, features, decoder)
        if isinstance(self.amount, tuple):
            regularize(prior, self.previous, features, *self.amount)
        elif self.amount is not None:
            match(prior, self.previous, features, self.amount)


class Pair(Derivative, Intercept):
    def keep_context(self, features, t):
        if t == 16:
            # Index 8 is the last committed picture. Retain its predecessor.
            self.anchor = super().keep_context(features, 7)
        return super().keep_context(features, t)


class Edited(Derivative, Renderer):
    def __init__(self, *args, previous, amount, returned, **kwargs):
        super().__init__(*args, **kwargs)
        self.previous = previous
        self.amount = amount
        self.returned = returned

    def keep_context(self, features, t):
        if t != 8:
            raise ValueError("Unexpected segment length")
        self.returned.append(super().keep_context(features, 7))
        return super().keep_context(features, t)


def replay(
    r,
    parent,
    tail,
    engine,
    active,
    profile,
    amount,
    *,
    pose=None,
    pool=None,
    prefix=None,
    blend=None,
    next_amount=None,
    timed_resume=False,
):
    """Do not measure saving a restored digest or checking a stored result."""
    saved = r.cursor
    edge = []
    q = partial(Edited, previous=parent, amount=amount, returned=edge)

    def advance():
        scope = nullcontext() if blend is None else blend[0].install(blend[1])
        with scope:
            segment, state = r.replace_suffix(tail, engine, q, active, profile)
        if pose is not None:
            segment, displacement, ok = pose.apply(prefix, segment, pool=pool)
            metadata.update(shift8=displacement, ok8=ok)
        return segment, state

    def resume():
        pictures = after(r)
        if pose is not None:
            pictures, displacement, ok = pose.apply(pixels[-2:], pictures, pool=pool)
            metadata.update(shift16=displacement, ok16=ok)
        return pictures

    metadata = {}
    try:
        (pixels, state), latency = f.timed(advance)
        r.restore(state)
        (r.previous,) = edge
        r.amount = next_amount if next_amount is not None else amount
        if pool is not None or timed_resume:
            later, metadata["resume"] = f.timed(resume)
        else:
            later = after(r)
        if r.cursor.position != tail.child.position + 16 * FS:
            raise ValueError("Wrong cursor")
        codes = tuple(
            f.hasharr(z)
            for c in (state, r.cursor)
            for z in (c.latents if len(c.pcm) else c.state[5])
        )
        return pixels, later, latency, codes, f.hasharr(r.cursor.state[2]), metadata
    finally:
        r.previous = r.amount = None
        r.restore(saved)


def motion(
    r,
    chunk,
    engine,
    case,
    *,
    smoke,
    region=None,
    trajectory=None,
    anchor_code=False,
    solve_joins=False,
    readouts=None,
    pool=None,
):
    if smoke:
        raise ValueError("Use the complete replay")
    baseline = None
    if trajectory != "sustained" and readouts is None:
        doc = ROOT.parent / "cutjump" / "trials.jsonl"
        fields = tuple(case)
        (baseline,) = [
            m
            for m in map(json.loads, doc.read_text().splitlines())
            if all(m[k] == case[k] for k in fields)
        ]
    torch.cuda.reset_peak_memory_stats()
    target = suffix_anchor.Trajectory(case["phase"]) if anchor_code else None

    def capture():
        with target.install() if target else nullcontext():
            return r.hold(chunk)

    (source, tail), ms = f.timed(capture)
    profile = r.active_profile
    initial = r.anchor
    old = after(r)
    if trajectory and profile != ("speaking" if trajectory == "sustained" else "onset"):
        raise ValueError(f"Expected {trajectory} control, found {profile}")
    if baseline and (
        baseline["source"] != f.hasharr(source) or baseline["old"] != f.hasharr(old)
    ):
        raise ValueError("Different speech or baseline")
    silent = np.zeros(15 * FS, np.int16)
    curve = torch.as_tensor(slope_curve(), device=r.b.device, dtype=r.b.dtype).view(
        1, 1, -1, 1, 1
    )
    choices = {
        "repair": (silent, None, None),
        "sameAudio": (chunk[8 * FS :], profile, None),
        "sameCue": (silent, profile, None),
        "slope": (silent, None, curve),
        "halfSlope": (silent, None, curve * 0.5),
    }
    if region is not None:

        def local(scale=1.0, up=False):
            field = preserve_lips(region, initial.shape[-2:], scale=scale, up=up)
            return curve * torch.as_tensor(
                field, device=curve.device, dtype=curve.dtype
            )

        choices = {
            "repair": choices["repair"],
            "halfSlope": choices["halfSlope"],
            "quarterSlope": (silent, None, curve * 0.25),
            "aboveSlope": (silent, None, local(up=True)),
            "smallSlope": (silent, None, local(0.75)),
            "lipFree": (silent, None, local()),
        }
    if trajectory:

        def path_arm(weight, *, exclude=True, up=False, boundary=1.0):
            mat = torch.as_tensor(
                penalty(weight, boundary=boundary),
                device=curve.device,
                dtype=curve.dtype,
            )
            field = (
                2 * preserve_lips(region, initial.shape[-2:], scale=0.75, up=up)
                if exclude
                else np.ones((1, 1))
            )
            mask = torch.as_tensor(field, device=curve.device, dtype=curve.dtype)
            return silent, None, (mat, mask)

        choices = {
            "repair": choices["repair"],
            "smallSlope": choices["smallSlope"],
            "unmasked": path_arm(1, exclude=False),
            "upperPath": path_arm(1, up=True),
            "weakPath": path_arm(0.25),
            "lipPath": path_arm(1),
        }
        if ("original", *choices) != TRAJECTORY:
            raise ValueError("Different path order")
    blends = {}
    later_weights = {}
    if target is not None:
        choices = {k: choices[k] for k in ("repair", "smallSlope")}
        for k, weights in suffix_anchor.masks(region, curve.device).items():
            blends[k] = (target, weights)
            choices[k] = choices["repair"]
        if ("original", *choices) != suffix_anchor.ARMS:
            raise ValueError("Unexpected blend controls")
        if solve_joins:
            # All temporal arms use the same spatial mask. Only the code
            # target moves in the displaced and constant controls.
            damp = path_arm(1, boundary=4)
            for key in (
                "easeBoth",
                "easeLater",
                "easeOnly",
                "upperPath",
                "uniformCode",
            ):
                choices[key] = choices["repair"] if key == "easeLater" else damp
                later_weights[key] = damp[-1]
                if key in ("easeBoth", "easeLater"):
                    blends[key] = blends["bothCode"]
            choices = {k: choices[k] for k in suffix_anchor.COMBINED[1:]}
    poses = {}
    if readouts is not None:
        if pool is None or not trajectory:
            raise ValueError("Confirmation requires the same renderer and thread pool")
        for arm in CONFIRM[-2:]:
            method, floor = strategy(arm, profile)
            choices[arm] = choices[method]
            poses[arm] = readouts[floor]
        if ("original", *choices) != CONFIRM:
            raise ValueError("Confirmation missing control")
    report = []
    fingerprints = set()
    lead = encode(source, True)
    from .separate import pictures

    _, extra = pictures(lead, 8)
    head = lead[: len(lead) - len(extra)]
    order = list(choices)
    if trajectory:
        from random import Random

        Random(str(tuple(case.values()))).shuffle(order)
    for name in ("original", *order):
        elapsed = 0.0
        timing = {}
        if name == "original":
            x, later = source, old
        else:
            segment, later, elapsed, h, rng, timing = replay(
                r,
                initial,
                tail,
                engine,
                *choices[name],
                pose=poses.get(name),
                pool=pool,
                prefix=source[6:8],
                blend=blends.get(name),
                next_amount=later_weights.get(name),
                timed_resume=solve_joins,
            )
            if name not in ("sameCue", "sameAudio"):
                fingerprints.add((() if target else h, rng))
            if len(fingerprints) > 1:
                raise ValueError("Decoder changed motion latents or sampler")
            x = np.concatenate([source[:8], segment])
        if not encode(x, True).startswith(head):
            raise ValueError("Encoded prediction changed before cut")
        raw = f.save(np.concatenate([x, later]))
        wire, size, _, prefix = coded(x, later)
        if baseline and name in ("original", "repair"):
            previous = baseline["methods"][int(name == "repair")]
            if (previous["raw"], previous["prefix"], previous["whole"]) != (
                raw,
                prefix,
                size,
            ):
                raise ValueError("Stored repair could not be reproduced")
        report.append(
            {
                "method": name,
                "raw": raw,
                "wire": wire,
                "prefix": prefix,
                "split": size,
                "whole": size,
                "elapsed": elapsed,
                "rank": len(report),
                **timing,
            }
        )
    report.sort(key=lambda m: ("original", *choices).index(m["method"]))
    if len({i["prefix"] for i in report}) != 1:
        raise ValueError("First eight pictures changed")
    return dict(
        **case,
        methods=report,
        profile=profile,
        service=ms,
        repair=report[1]["elapsed"],
        context=initial.numel() * initial.element_size()
        + (target.nbytes if target else 0),
        **({"code_bytes": target.nbytes} if target else {}),
        matched=True,
        peak=torch.cuda.max_memory_allocated(),
    )
