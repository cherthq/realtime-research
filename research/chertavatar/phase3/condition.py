"""A per-portrait projection cache and optional temporal reference readout.

Only the image-conditioning branch is constant. The live noisy latent
continues through patchify_proj, including on a hit. Nothing here can cache
the effects of history, diffusion time, speech, pose or text.
"""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import torch


def same(a, b):
    """Bit-for-bit comparison. Do not reuse a view of mutable input memory."""
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def projected(projection, gate, x):
    y = projection(x)
    if gate is not None:
        y = y * (2.0 * torch.sigmoid(gate(y)))
    return y


class ReferenceChannel:
    """One frozen model, one serialized session and one allocated entry.

    A different source or precision takes the original path without displacement.
    Experimental substitutions are limited to active tokens with verified input.
    """

    def __init__(self, model, *, replacement=None):
        self.model = model
        self.owner = model.video_args_preprocessor.simple_preprocessor
        self.proj = self.owner.channel_condition_proj
        self.gate = self.owner.channel_condition_gate
        self.entry = None
        self.replacement = replacement
        self.hits = self.misses = self.changes = 0
        if self.proj is None:
            raise ValueError("Missing reference projection")

    def __call__(self, x):
        if x.ndim != 3 or x.shape[0] != 1 or not x.is_floating_point():
            raise ValueError("Expected one channel-conditioning sequence")
        device = x.device.type
        spec = (
            tuple(x.stride()),
            torch.is_autocast_enabled(device),
            torch.get_autocast_dtype(device),
            torch.get_float32_matmul_precision(),
        )
        if self.entry is not None:
            key, original, value = self.entry
            if spec == key and same(x, original):
                self.hits += 1
                return value
            self.changes += 1
            if self.replacement is not None:
                raise ValueError(
                    "Different portrait or context in temporal reference test"
                )
            return projected(self.proj, self.gate, x)
        material = x if self.replacement is None else self.replacement(x)
        value = self.project(x, material)
        self.entry = spec, x.detach().clone(), value.detach()
        self.misses += 1
        return value

    def project(self, source, material):
        return projected(self.proj, self.gate, material)

    def stats(self):
        size = 0 if self.entry is None else sum(x.nbytes for x in self.entry[1:])
        return {
            "hits": self.hits,
            "fills": self.misses,
            "bypass": self.changes,
            "size": size,
        }

    @contextmanager
    def install(self, model):
        if (
            model is not self.model
            or model.training
            or torch.is_grad_enabled()
            or self.owner is not model.video_args_preprocessor.simple_preprocessor
            or self.owner.channel_condition_proj is not self.proj
            or self.owner.channel_condition_gate is not self.gate
            or self.proj.training
            or (self.gate is not None and self.gate.training)
        ):
            raise ValueError("Need the original frozen preprocessor")
        # Gate and projection are computed together. The first and second
        # evaluators can share the value even if their noise levels differ.
        with (
            patch.object(self.owner, "channel_condition_proj", self),
            patch.object(self.owner, "channel_condition_gate", None),
        ):
            yield


def prove_inactive(proj, gate):
    """Inspect the loaded operators. An untrained optional path can be zero.

    Do not extrapolate this observation to a different model, quantization,
    attached LoRA or trainable reference adapter.
    """
    counts = {}
    for name, op in (("project", proj), ("gate", gate)):
        if (
            type(op) is not torch.nn.Linear
            or op.training
            or "forward" in vars(op)
            or op._forward_hooks
            or op._forward_pre_hooks
        ):
            raise ValueError("Require ordinary frozen linear operations")
        parameters = list(op.parameters())
        counts[name] = sum(v.numel() for v in parameters)
        if any(torch.count_nonzero(x).item() for x in parameters):
            raise ValueError("Nonzero optional channel weights")
    return counts


class InactiveChannel:
    """One fixed, read-only checkpoint, outside transformer graph capture.

    Skip even the addition only for finite inputs to the verified zero
    projection. Fail the study if a module changes, rather than guessing.
    """

    def __init__(self, model):
        self.model = model
        self.owner = model.video_args_preprocessor.simple_preprocessor
        self.proof = prove_inactive(
            self.owner.channel_condition_proj, self.owner.channel_condition_gate
        )
        self.params = self.parameters()
        self.omitted = 0
        self.ordinary = 0

    def parameters(self):
        ops = self.owner.channel_condition_proj, self.owner.channel_condition_gate
        return tuple(
            (id(m), id(p), None if p.is_inference() else p._version)
            for m in ops
            for p in m.parameters()
        )

    @contextmanager
    def install(self, model):
        owner = self.owner
        if (
            model is not self.model
            or torch.is_grad_enabled()
            or model.training
            or model.video_args_preprocessor.simple_preprocessor is not owner
            or self.params != self.parameters()
        ):
            raise ValueError("Zero projection was certified on another model")
        original = owner.prepare

        def prepare(modality, *args, **kwargs):
            channel = modality.channel_condition
            if (
                channel is None
                or channel.shape != modality.latent.shape
                or channel.dtype != modality.latent.dtype
                or not torch.isfinite(channel).all().item()
            ):
                self.ordinary += 1
            else:
                modality = replace(modality, channel_condition=None)
                self.omitted += 1
            return original(modality, *args, **kwargs)

        with patch.object(owner, "prepare", prepare):
            yield

    def stats(self):
        if self.params != self.parameters() or self.proof != prove_inactive(
            self.owner.channel_condition_proj, self.owner.channel_condition_gate
        ):
            raise ValueError("Frozen projection changed during measurement")
        return {**self.proof, "omitted": self.omitted, "ordinary": self.ordinary}
