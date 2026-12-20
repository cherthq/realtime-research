"""Reuse only deterministic schedule and position embeddings on one frozen model.

The coordinates and noise levels are small. A byte check covers both modalities
once per evaluation. Incoming waveform, current noised latents, reference,
channel conditions, masks, context and AR history still take the original path.
No cache entry refers to a modality object, a prompt or an output frame.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

# The pinned preprocessor reads self and cross coordinates in a fixed order.
# The current activations and text are never passed into these functions.
PURE = (
    "_prepare_timestep",
    "_prepare_positional_embeddings",
    "_prepare_cross_attention_timestep",
)


def coordinates(video, audio):
    values = []
    spec = []
    for m in (video, audio):
        spec.append((m.latent.dtype, m.latent.device, tuple(m.latent.shape)))
        for value in (m.timesteps, m.positions, m.sigma):
            spec.append(
                (tuple(value.shape), value.dtype, value.device, tuple(value.stride()))
            )
            values.append(value.contiguous().reshape(-1).view(torch.uint8))
    device = video.latent.device.type
    spec.extend((torch.is_autocast_enabled(device), torch.get_autocast_dtype(device)))
    return tuple(spec), torch.cat(values)


class Schedule:
    """One entry per denoising evaluation, owned by a serialized graph engine."""

    def __init__(self, model, *, steps=2):
        if steps not in (2, 4):
            raise ValueError("Expected two or four solver evaluations")
        self.steps = steps
        self.model = model
        self.entries = {}
        self.hit = self.miss = self.changed = 0

    def stats(self):
        def n(x):
            if isinstance(x, (list, tuple)):
                return sum(map(n, x))
            return x.numel() * x.element_size()

        return {
            "schedule_hits": self.hit,
            "schedule_fills": self.miss,
            "schedule_changes": self.changed,
            "schedule_bytes": sum(
                n(raw) + sum(n(v) for v in data.values())
                for _, raw, data in self.entries.values()
            ),
        }

    @contextmanager
    def install(self, model):
        if model is not self.model or model.training or torch.is_grad_enabled():
            raise ValueError(
                "Schedule reuse requires the same immutable inference model"
            )
        v, a = model.video_args_preprocessor, model.audio_args_preprocessor
        first, second = v.prepare, a.prepare
        active = None
        step = 0

        def begin(video, audio):
            nonlocal active, step
            if active is not None or step >= self.steps or audio is None:
                raise ValueError("Expected paired video and audio evaluations")
            desc, raw = coordinates(video, audio)
            stored = self.entries.get(step)
            if stored is None:
                self.miss += 1
                record = {}
                reuse = False
            elif desc == stored[0] and torch.equal(raw, stored[1]):
                self.hit += 1
                record = stored[2]
                reuse = True
            else:
                # Keep the original signatures. Unrecognized inputs pay
                # the upstream cost, never the cost of unbounded growth.
                self.changed += 1
                record = None
                reuse = False
            active = (video, audio, desc, raw, record, reuse)
            return apply(v, first, video, audio, record, reuse, 0)

        def finish(audio, video):
            nonlocal active, step
            if active is None or video is not active[0] or audio is not active[1]:
                raise ValueError("Preprocessor call order changed")
            _, _, desc, raw, record, reuse = active
            result = apply(a, second, audio, video, record, reuse, 1)
            if not reuse and record is not None:
                self.entries[step] = (desc, raw, record)
            active = None
            step += 1
            return result

        with patch.object(v, "prepare", begin), patch.object(a, "prepare", finish):
            yield
        if active is not None or step != self.steps:
            raise ValueError("Unexpected sampler schedule")


def apply(owner, prepare, modality, other, record, reuse, index):
    if record is None:
        return prepare(modality, other)
    counts = dict.fromkeys(PURE, 0)

    def wrap(name, fn):
        def run(*args, **kwargs):
            key = index, name, counts[name]
            counts[name] += 1
            if reuse:
                return record[key]
            value = fn(*args, **kwargs)
            record[key] = value
            return value

        return run

    with ExitStack() as stack:
        for name in PURE:
            obj = owner if name == PURE[-1] else owner.simple_preprocessor
            stack.enter_context(patch.object(obj, name, wrap(name, getattr(obj, name))))
        value = prepare(modality, other)
    if counts[PURE[1]] != 2 or counts[PURE[2]] != 1 or counts[PURE[0]] not in (1, 2):
        raise ValueError("Unexpected set of position or noise embeddings")
    if reuse and sum(counts.values()) != sum(1 for key in record if key[0] == index):
        raise ValueError("Schedule embedding count changed")
    return value
