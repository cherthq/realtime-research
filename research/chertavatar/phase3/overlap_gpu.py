"""Keep the checkpointed motion fixed and offer an optional two-sided VAE join."""

import time
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from realtime.streaming import GeneratedBatch

from .boundary import shift
from .decoder import decode_slice
from .engine import Renderer
from .overlap import combine
from .runtime import CalibratedBank
from .stitch import Offer

WIDTH = 8


@dataclass(frozen=True)
class Choice(GeneratedBatch):
    overlap: Offer


def fallback(x, previous, weights, decoder, appearance):
    """Only the first six ticks can change under the normal five-tick fade."""
    from ltx_core.model.video_vae.ops import unpatchify

    if weights.shape[2] != 6:
        raise ValueError("Wrong correction span")
    prefix = x[:, :, WIDTH : WIDTH + 8].clone()
    shift(previous[:, :, -1:], prefix, weights)
    # Direct forwards avoid the registered crop for the longer alternative.
    y = decoder.conv_norm_out.forward(prefix)
    if appearance is not None:
        y = appearance(decoder.conv_norm_out, (), y)
    y = decoder.conv_out.forward(decoder.conv_act(y), causal=False)
    if y.shape[2] != 8:
        raise ValueError("Expected a symmetric final convolution")
    y = unpatchify(
        y[:, :, 1:-1].contiguous(), patch_size_hw=decoder.patch_size, patch_size_t=1
    )
    rgb = (((y[0] + 1.0) / 2.0).clamp(0, 1) * 255.0).to(torch.uint8)
    return rgb.permute(1, 2, 3, 0).contiguous()


def dual(decode, z, decoder, generator, previous, weights, appearance=None):
    """Two readouts from one decoder pass. Return only the shared end state."""
    saved = []

    def hook(module, args):
        (x,) = args
        if x.size(2) != WIDTH + 18:
            raise ValueError("Expected eight old ticks, sixteen new ticks and halos")
        head = fallback(x, previous, weights, decoder, appearance)
        x[:, :, : WIDTH + 1].copy_(combine(previous, x, WIDTH))
        saved.append((head, x[:, :, -2:-1].clone()))

    with ExitStack() as handlers:
        layer = decoder.conv_norm_out
        handlers.enter_context(layer.register_forward_pre_hook(hook))
        if appearance is not None:
            handlers.enter_context(layer.register_forward_hook(appearance))
        rgb = decode_slice(decode, z, decoder, 25 - WIDTH, 41, generator=generator)
    ((head, context),) = saved
    alternate = rgb[: WIDTH + 6].clone()
    regular = rgb[WIDTH:]
    regular[:6].copy_(head)
    return regular, alternate, context


class Extended(Renderer):
    eligible = False
    proposal = None

    def keep_context(self, features, t):
        if t + 1 == features.size(2):
            return features[:, :, -(WIDTH + 1) :].clone()
        return super().keep_context(features, t)

    def adjust(self, prior, features, decoder):
        super().adjust(prior[:, :, -1:], features, decoder)

    def decode_window(self, decode, z, start, end, decoder, *, generator):
        before = self.cursor.decoder_context
        if not (self.eligible and (start, end) == (0, 16) and before is not None):
            yield from super().decode_window(
                decode, z, start, end, decoder, generator=generator
            )
            return
        if (
            self.exposure
            or self.readout
            or self.output_head
            or self.split
            or self.narrow
        ):
            raise ValueError("Use the global lighting correction alone")
        regular, self.proposal, context = dual(
            decode, z, decoder, generator, before, self.weights, self.appearance
        )
        self.ends.append(context)
        slots = regular.new_zeros((32, *regular.shape[1:]))
        slots[:16].copy_(regular)
        yield slots


class Bank(CalibratedBank):
    prior = None

    @torch.inference_mode()
    def render(self, audio, request):
        started = time.monotonic()
        previous = self.prior
        self.prior = None
        if self.renderer is not None:
            self.renderer.proposal = None
            self.renderer.eligible = (
                previous == (request.parent.token, audio.epoch, audio.response_id)
                and audio.response_id != "idle"
                and (request.retain[0] is not request.parent or request.revisable_tail)
                and len(request.children) == 1
            )
        values = super().render(audio, request)
        self.prior = (request.children[-1].token, audio.epoch, audio.response_id)
        if self.renderer.proposal is None:
            return values
        (batch,) = values
        pair = self.renderer.proposal.cpu().numpy()
        self.renderer.proposal = None
        offer = Offer(request.parent, pair[:WIDTH], pair[WIDTH:])
        return (Choice(batch.audio, batch.frames, time.monotonic() - started, offer),)
