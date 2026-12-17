"""Within-block, post-RoPE projection reuse for the private two-step sampler.

The projected-history ablation tries to reuse the self-attention prefix
across noise levels. That assumption failed the pixel comparison. Keep
it off for the checkpoint renderer, which still projects each history.
Cross-modal scale and shift depend on the step in both implementations.
"""

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import fixed as f
import history
import numpy as np
import torch
from research.chertavatar.phase2 import RenderAborted
from research.chertavatar.phase2.windows import (
    VIDEO_TOKENS,
    WindowRenderer,
    window_attention,
)

from .boundary import curve, shift, split_shift
from .decoder import decode_window
from .lead import limit_lookahead

PATHS = tuple(history.MAP)
FIELDS = ("video_self", "audio_self", "audio_cross", "video_cross")


def drop(cache, fields):
    for block in cache.block_caches:
        for name in fields:
            setattr(block, name + "_history", None)
            setattr(block, name + "_history_pe", None)


class Engine:
    def __init__(self, projected=False):
        if PATHS != ("vv", "aa", "va", "av"):
            raise RuntimeError("Attention path order changed")
        self.projected = projected
        self.enhance = None
        self.read_anchor = None
        self.pixels = None

    def select(self, b, profile):
        """Eager mode always computes the requested prompt."""

    def prepare(self, cache, key, left, q, k, v):
        if not self.projected:
            if self.read_anchor is not None:
                v = self.read_anchor(key, left, k, v)
            return q, k, v
        step, index = key
        # Keys are already rotated at native positions. The window never moves
        # inside a checkpoint. Use a separate bank for each cross-attention sigma.
        shared = index % 4 < 2
        key = (0 if shared else step, index)
        table = cache.projections
        if key in table:
            kh, vh = table[key]
            k, v = torch.cat((kh, k), 1), torch.cat((vh, v), 1)
        else:
            if k.shape[1] <= left or cache.populated and (shared or not step):
                raise RuntimeError("Missing history projections")
            table[key] = k[:, :left].clone(), v[:, :left].clone()
        return q, k, v

    def compute(self, step, run, video, audio, cache, prefix, result):
        first = prefix is None
        if self.projected and first and step == 0:
            cache.projections = {}
        out = run(video, audio, cache, prefix, result)
        if self.projected and first:
            # Drop hidden states only once both modalities can use the new
            # bank. Never mutate a cache reached from a committed checkpoint.
            drop(cache, FIELDS[:2] if step == 0 else FIELDS[2:])
        return out

    def execute(self, step, run, stop, *args):
        if stop is not None and stop.is_set():
            raise RenderAborted
        return self.compute(step, run, *args)


class Renderer(WindowRenderer):
    """An explicit, per-owner alternative to the Phase 2 renderer."""

    def __init__(
        self,
        b,
        *,
        engine=None,
        trim=True,
        narrow=False,
        gain=0.0,
        fade=5,
        split=None,
        appearance=None,
        quiet_look=None,
        output_head=None,
        exposure=None,
        rgb_hook=None,
        readout=None,
        channel=None,
        quarter_fill=None,
    ):
        super().__init__(b, step=getattr(engine, "window", 16))
        self.engine = engine if engine is not None else Engine(projected=False)
        self.checkpoint_buffers = getattr(
            getattr(self.engine, "workspace", None), "new_buffers", None
        )
        if getattr(self.engine, "cache_reference", False) and not self.engine.priming:
            if channel is not None:
                raise ValueError("Do not combine separate portrait caches")
            from .condition import ReferenceChannel

            # Each new session and each independent branch test owns its
            # input snapshot, never an entry in the worker's graph pool.
            channel = ReferenceChannel(b.modules.transformer.velocity_model)
        self.channel = channel
        self.readback = None
        self.quarter_fill = quarter_fill
        self.support = None
        if quarter_fill and (self.step != 8 or not trim or not gain):
            raise ValueError(
                "Quarter filling requires the eight-tick corrected decoder"
            )
        self.trim = trim
        if narrow and not trim:
            raise ValueError("Edge pruning requires the support-trimmed decoder")
        self.narrow = narrow
        if not 0.0 <= gain <= 1.0 or gain and not trim:
            raise ValueError("Invalid decoder correction")
        self.weights = None
        if appearance and not gain:
            raise ValueError("Calibrated appearance requires a decoder overlap")
        self.appearance = appearance
        if output_head is not None and (f.WIDTH != 512 or not gain):
            raise ValueError("The 5:4 output head expects the corrected 512 decoder")
        self.output_head = output_head
        if exposure is not None and (not gain or f.WIDTH not in (512, 640)):
            raise ValueError("The exposure test requires a corrected 4:3 decoder")
        self.exposure = exposure
        if rgb_hook is not None and (
            exposure is not None
            or output_head is not None
            or not trim
            or f.WIDTH != 512
        ):
            raise ValueError("One output correction is allowed")
        if readout is not None and (
            not appearance
            or exposure is not None
            or rgb_hook is not None
            or output_head is not None
            or self.step != 16
            or not trim
        ):
            raise ValueError(
                "Use the corrected steady-state decoder for a detail readout"
            )
        self.readout = readout
        self.rgb_hook = rgb_hook
        self.quiet_look = quiet_look
        self.split = split
        if split and (not gain or fade <= 3 or split not in ("band", "motion")):
            raise ValueError("Invalid frequency or motion split")
        self.ends = []
        if gain:
            self.weights = torch.as_tensor(
                curve(fade) * gain, device=b.device, dtype=b.dtype
            ).view(1, 1, -1, 1, 1)
            if split:
                self.short = torch.as_tensor(
                    curve(3) * gain, device=b.device, dtype=b.dtype
                ).view(1, 1, -1, 1, 1)

    def select_profile(self, profile):
        self.engine.select(self.b, profile)
        self.active_profile = profile

    def render(self, observed, epoch, profile, *, idle_pair=False, stop=None):
        if self.quiet_look is not None:
            if not idle_pair:
                observed = limit_lookahead(observed, self.step, self.quiet_look, f.FS)
            profile = None
        p = self.cursor
        self.ends = []
        try:
            # A silence-only prefix always uses the same decoder extent,
            # even if the caller will never request its speculative tail.
            pair = idle_pair or (
                self.step == 16 and not len(p.pcm) and not np.any(observed)
            )
            if self.quarter_fill:
                from .quarter import Support

                self.support = Support(
                    self.quarter_fill, epoch, observed, p.decoder_draft
                )
            with ExitStack() as hooks:
                if self.readback is not None:
                    start = len(p.pcm) // f.FS
                    hooks.enter_context(
                        self.readback.bind(
                            self.b, start, 32 if pair else start + self.step
                        )
                    )
                if self.channel is not None:
                    hooks.enter_context(
                        self.channel.install(self.b.modules.transformer.velocity_model)
                    )
                if getattr(self.engine, "embedding_cache", None) is not None:
                    hooks.enter_context(
                        self.engine.embedding_cache.install(
                            self.b.modules.transformer.velocity_model
                        )
                    )
                if getattr(self.engine, "pixels", None) is not None:
                    hooks.enter_context(
                        self.engine.pixels.install(self.b.modules.video_decoder)
                    )
                if getattr(self.engine, "audio_path", None) is not None:
                    from .prepared import install

                    hooks.enter_context(install(self.engine.audio_path))
                if self.rgb_hook is not None:
                    hooks.enter_context(
                        self.b.modules.video_decoder.register_forward_hook(
                            self.rgb_hook
                        )
                    )
                display = []
                if self.output_head is not None and self.exposure is not None:
                    # Project the calibrated 8-bit image. Retain the regular
                    # readback and its time and confine the tap to this call.
                    correct = self.exposure

                    def corrected(rgb):
                        x = correct(rgb)
                        display.append(self.output_head(x))
                        return x

                    hooks.enter_context(patch.object(self, "exposure", corrected))
                elif self.output_head is not None:
                    # Observe the decoder before its first 8-bit conversion.
                    # Keep its regular 512 readback in the timed control.

                    def project(module, inputs, rgb):
                        n = 32 if pair else 16
                        if rgb.shape != (1, 3, n, 384, 512):
                            raise ValueError("Unexpected subpixel input")
                        x = rgb[0].permute(1, 2, 3, 0)
                        display.append(self.output_head(x, normalized=True))

                    hooks.enter_context(
                        self.b.modules.video_decoder.register_forward_hook(project)
                    )
                value = super().render(
                    observed, epoch, profile, idle_pair=pair, stop=stop
                )
                if self.output_head is not None:
                    (screen,) = display
                    frames = screen.cpu().numpy()
                    value = (
                        (frames[:16].copy(), frames[16:].copy(), value[2])
                        if pair
                        else frames
                    )
            if stop is not None and stop.is_set():
                raise RenderAborted
            if pair and not idle_pair:
                value = value[0]
            if self.weights is None:
                return value
            if not self.ends:
                raise RuntimeError("No continuation features")
            self.cursor = replace(
                self.cursor,
                decoder_context=self.ends[0],
                decoder_draft=self.support.next if self.support else None,
            )
            if idle_pair:
                left, right, last = value
                return left, right, replace(last, decoder_context=self.ends[1])
            return value
        except BaseException:
            self.restore(p)
            raise
        finally:
            self.ends = []
            self.support = None

    def attention(self, b, prior, size, saved, stop):
        return window_attention(
            b, prior, size, saved, stop, engine=self.engine, video_tokens=VIDEO_TOKENS
        )

    def keep_context(self, features, t):
        return features[:, :, t : t + 1].clone()

    def adjust(self, prior, features, decoder):
        if self.split:
            split_shift(prior, features, self.short, self.weights, self.split)
        else:
            shift(prior, features, self.weights)

    def decode_window(self, decoder, z, start, end, *args, **kwargs):
        if not self.trim:
            return super().decode_window(decoder, z, start, end, *args, **kwargs)
        if self.support is not None:
            z = self.support.fill(z, start, end)
        values = decode_window(
            decoder, z, start, end, *args, narrow=self.narrow, **kwargs
        )
        if self.weights is None:
            return values

        def reconcile(module, inputs):
            (features,) = inputs
            # The support calculation leaves one neighboring frame before
            # the requested interval for the final symmetric convolution.
            if features.shape[2] != end - start + 1 + int(end < 32):
                raise ValueError("Unexpected decoder feature extent")
            prev = self.cursor.decoder_context
            if prev is not None:
                self.adjust(prev, features, args[0])
            for t in range(self.step, end - start + 1, self.step):
                self.ends.append(self.keep_context(features, t))

        def render():
            layer = args[0].conv_norm_out
            with ExitStack() as scope:
                scope.enter_context(layer.register_forward_pre_hook(reconcile))
                appearance = self.appearance
                if self.readout is not None:
                    from .surface import readout_hooks

                    appearance, apply = readout_hooks(*self.readout, appearance)
                    scope.enter_context(args[0].register_forward_hook(apply))
                if appearance:
                    scope.enter_context(layer.register_forward_hook(appearance))
                for frames in values:
                    if self.exposure is not None:
                        frames[start:end].copy_(self.exposure(frames[start:end]))
                    yield frames

        return render()
