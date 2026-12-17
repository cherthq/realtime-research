"""Reusable, per-worker preprocessing for the fixed 48 kHz avatar clock.

Keep the trained LTX encoder intact. Reuse the filter banks, never a piece
of caller speech. An optional independent slot contains only the verified
result of a conventional all-zero 71-tick encode.
"""

import math
from contextlib import nullcontext
from unittest.mock import patch

import torch


def signature(audio):
    w = audio.waveform
    return (
        audio.sampling_rate,
        w.device,
        w.dtype,
        w.shape,
        w.stride(),
        torch.is_autocast_enabled(w.device.type),
    )


def exact_zero(audio):
    return not bool(torch.count_nonzero(audio.waveform).item())


def make_processor(encoder, audio, *, sinc):
    from ltx_core.model.audio_vae.ops import AudioProcessor
    from ltx_core.types import Audio

    options = {
        "target_sample_rate": encoder.sample_rate,
        "mel_bins": encoder.mel_bins,
        "mel_hop_length": encoder.mel_hop_length,
        "n_fft": encoder.n_fft,
    }
    w = audio.waveform
    if not sinc or audio.sampling_rate == encoder.sample_rate:
        return AudioProcessor(**options).to(device=w.device)

    # Match the functional path's dtype AND device. Building a resampler
    # with its default CPU/double kernel is not an equivalence guarantee.
    from torchaudio.functional.functional import (
        _apply_sinc_resample_kernel,
        _get_sinc_resample_kernel,
    )

    dtype = w.dtype
    src, target = audio.sampling_rate, encoder.sample_rate
    factor = math.gcd(src, target)
    coeffs, width = _get_sinc_resample_kernel(
        src, target, factor, device=w.device, dtype=w.dtype
    )

    class FixedProcessor(AudioProcessor):
        def resample_audio(self, item):
            wave = item.waveform
            if (
                item.sampling_rate != src
                or wave.device != coeffs.device
                or wave.dtype != dtype
            ):
                raise ValueError("Changed input to static resampler")
            result = _apply_sinc_resample_kernel(
                wave, src, target, factor, coeffs, width
            )
            return Audio(
                waveform=result.to(device=wave.device, dtype=wave.dtype),
                sampling_rate=target,
            )

    return FixedProcessor(**options).to(device=w.device)


class Prepared:
    """One serialized, frozen encoder, with fallback for any other shape."""

    def __init__(self, encoder, sample, *, sinc=True, zero=False, graph=False):
        from ltx_core.model.audio_vae import encode_audio
        from ltx_core.types import Audio

        if (
            sample.waveform.shape != (1, 2, 71 * 1920)
            or sample.sampling_rate != 48000
            or not exact_zero(sample)
        ):
            raise ValueError("Prime from a warm all-zero input only")
        self.encode = encode_audio
        self.layout = signature(sample)
        self.autocast = torch.get_autocast_dtype(sample.waveform.device.type)
        self.encoder = encoder
        self.processor = make_processor(encoder, sample, sinc=sinc)
        self.blank = None
        self.graph = None
        self.hits = self.calls = self.bypass = 0
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.static = Audio(sample.waveform.clone(), sample.sampling_rate)
                for _ in range(3):
                    self.forward(self.static)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self.forward(self.static)
            torch.cuda.current_stream().wait_stream(stream)
        original = self.encode(sample, encoder)
        if not torch.equal(original, self.forward(sample)) or not torch.equal(
            original, self.run(sample)
        ):
            raise ValueError("Zero audio feature mismatch")
        if zero:
            self.blank = original.clone()

    def forward(self, audio):
        return self.encode(audio, self.encoder, self.processor)

    def run(self, audio):
        if self.graph is None:
            return self.forward(audio)
        self.static.waveform.copy_(audio.waveform)
        self.graph.replay()
        out = self.output.clone()
        self.static.waveform.zero_()
        return out

    def __call__(self, audio, encoder):
        if (
            encoder is not self.encoder
            or signature(audio) != self.layout
            or torch.get_autocast_dtype(audio.waveform.device.type) != self.autocast
        ):
            self.bypass += 1
            return self.encode(audio, encoder)
        self.calls += 1
        if self.blank is not None and exact_zero(audio):
            self.hits += 1
            return self.blank.clone()
        return self.run(audio)

    def counters(self):
        return {
            "audio_calls": self.calls,
            "silent_reuses": self.hits,
            "audio_bypassed": self.bypass,
        }

    @classmethod
    def prime(cls, b, *, graph=False):
        from ltx_core.types import Audio

        w = torch.zeros(1, 2, 71 * 1920, device=b.device, dtype=torch.float32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=b.dtype):
            return cls(b.modules.audio_encoder, Audio(w, 48000), zero=True, graph=graph)


def install(obj):
    from realtime.gpu import avatarforever

    return (
        nullcontext()
        if obj is None
        else patch.object(avatarforever, "encode_audio", obj)
    )
