"""Frozen startup feedback. A late reply cannot alter the appearance condition."""

from dataclasses import dataclass

import torch

from .condition import ReferenceChannel, prove_inactive, same

ARMS = ("balance", "encoded", "predicted", "reverse")
MIX = 0.25
LIMIT = 0.10


@dataclass(frozen=True)
class ActiveTokens:
    source: torch.Tensor
    updated: torch.Tensor

    def __call__(self, x):
        if x.shape != (1, self.source.size(1) * 3, self.source.size(2)):
            raise ValueError("Expected two history blocks and one active block")
        history, current = x.split([2 * self.source.size(1), self.source.size(1)], 1)
        if history.count_nonzero().item() or not same(self.source.to(x.dtype), current):
            raise ValueError("Unexpected reference or nonzero historical input")
        if self.updated.shape != self.source.shape:
            raise ValueError("Invalid temporal intervention")
        return torch.cat((history, self.updated.to(x.dtype)), dim=1)


def feedback(still, sequence, sign):
    """Use the constant temporal component. Do not copy the warm-up poses."""
    if (
        still.ndim != 5
        or still.shape[:1] != (1,)
        or still.shape[2] != 1
        or sequence.shape != (*still.shape[:2], 4, *still.shape[3:])
        or not still.is_floating_point()
        or not sequence.is_floating_point()
        or sign not in (1, -1)
    ):
        raise ValueError("Need one still and a complete four-code warm-up")
    ref = still.float()
    norm = ref.norm()
    delta = sequence.float().mean(2, keepdim=True) - ref
    gain = (LIMIT * norm / delta.norm().clamp_min(1e-8)).clamp(max=MIX)
    updated = (ref + sign * gain * delta).to(still.dtype)
    shift = (updated.float() - ref).norm() / norm.clamp_min(1e-8)
    if not 0 < float(shift) <= LIMIT + 0.005:
        raise ValueError("Invalid magnitude of appearance change")
    return updated, float(gain), float(shift)


class SharedProjection(ReferenceChannel):
    """Use the learned *video* input projection on a bounded displacement.

    The optional portrait projection is inactive on the frozen checkpoint.
    Supply a precomputed additive residual in the same representation, once
    per new portrait. Historical tokens remain exactly zero.
    """

    STRENGTH = 0.1

    def project(self, source, material):
        import torch.nn.functional as F

        prove_inactive(self.proj, self.gate)
        original = super().project(source, material)
        if original.count_nonzero().item():
            raise ValueError("The optional channel influences this model")
        patch = self.owner.patchify_proj
        if (
            type(patch) is not torch.nn.Linear
            or patch.training
            or patch.weight.shape != self.proj.weight.shape
        ):
            raise ValueError("Expected the frozen noisy-video projection")
        self.level = 0.0
        if self.replacement is None:
            return original
        # The clean reference uses no noise offset. Project a difference
        # without reintroducing the bias of the main video stream.
        n = source.shape[1] // 3
        active = source[:, -n:]
        residual = material[:, -n:].float() - active.float()
        signal = F.linear(active, patch.weight)
        change = F.linear(residual.to(active.dtype), patch.weight)
        norm = signal.float().norm().clamp_min(1e-8)
        gain = (0.02 * norm / change.float().norm().clamp_min(1e-8)).clamp(
            max=self.STRENGTH
        )
        delta = (gain * change.float()).to(original.dtype)
        self.level = float(delta.float().norm() / norm)
        if not 0 < self.level <= 0.0201:
            raise ValueError("Unbounded or absent projected displacement")
        original[:, -n:].copy_(delta)
        return original

    def stats(self):
        return {
            **super().stats(),
            "strength": self.STRENGTH,
            "relative_norm": self.level,
        }


def conditions(b, frames, *, active=False):
    """Share one VAE pass between the re-encode intervention and its control."""
    import fixed as f

    if frames.shape != (25, f.HEIGHT, f.WIDTH, 3):
        raise ValueError("Need exactly the last 25 quiet frames")

    def encode():
        pixels = torch.as_tensor(frames, device=b.device).permute(3, 0, 1, 2)[None]
        pixels = (pixels.float() / 127.5 - 1.0).to(b.dtype)
        with torch.autocast("cuda", dtype=b.dtype):
            return b.modules.video_encoder(pixels)

    encoded, ms = f.timed(encode)
    preset = b.reference
    patch = b.pipeline.pipeline_components.video_patchifier.patchify
    source, mark = f.timed(lambda: patch(preset.repeat(1, 1, 4, 1, 1)).contiguous())
    result = {}
    records = []
    for method in ARMS:
        source_code = b.previous[0] if method == "predicted" else encoded

        def prepare(method=method, source_code=source_code):
            if method == "balance":
                return None, 0.0, 0.0
            updated, gain, shift = feedback(
                preset, source_code, -1 if method == "reverse" else 1
            )
            return (
                ActiveTokens(source, patch(updated.repeat(1, 1, 4, 1, 1)).contiguous()),
                gain,
                shift,
            )

        (tokens, gain, shift), conversion = f.timed(prepare)
        variant = SharedProjection if active else ReferenceChannel
        result[method] = variant(
            b.modules.transformer.velocity_model, replacement=tokens
        )
        records.append(
            {
                "method": method,
                "encode_ms": ms if method in ("encoded", "reverse") else 0.0,
                "map_ms": conversion + (mark if tokens is not None else 0),
                "gain": gain,
                "shift": shift,
            }
        )
    return result, records
