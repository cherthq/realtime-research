"""Preserve the 48-to-24 kHz filter across independently encoded packets."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

# The default 2:1 polyphase FIR reaches twenty input samples to either side.
MARGIN = 24


class MatchedPCM:
    """Keep the first real 48 kHz conversion per 20 ms frame for paired replays.

    LiveKit's PCM16 conversion varies by a couple of units across new resamplers.
    Still run and check the converter at the real arrival time on every arm.
    Reuse only a frame whose source bytes and length match the current input.
    """

    def __init__(self, resampler, frames):
        self.resampler = resampler
        self.frames = frames
        self.index = 0
        self.peak = 0

    def push(self, data):
        current = self.resampler.push(data)
        if self.index == len(self.frames):
            self.frames.append((bytes(data), current.copy()))
        source, reference = self.frames[self.index]
        if source != data or current.shape != reference.shape:
            raise ValueError("Mismatched input or conversion length")
        delta = np.abs(current.astype(np.int32) - reference)
        self.peak = max(self.peak, int(delta.max(initial=0)))
        if self.peak > 2:
            raise ValueError("Resampled audio exceeded expected PCM16 rounding")
        self.index += 1
        return reference.copy()


@dataclass(frozen=True)
class Tail:
    epoch: int
    end: int
    samples: np.ndarray


def downsample(pcm):
    return resample_poly(pcm.astype(np.float32), 1, 2).clip(-32768, 32767).astype("<i2")


def packet_pcm(audio, previous):
    """Pure function. Accept the returned state only if the packet is sent."""
    start = audio.sample_start
    left = np.zeros(MARGIN, np.int16)
    if previous is not None and (previous.epoch, previous.end) == (audio.epoch, start):
        left = previous.samples
    # Only use future samples that were provided to the renderer. The no-lookahead
    # ablation therefore has a one-sided right edge. Never wait for future input.
    raw = np.concatenate((left, audio.pcm, audio.lookahead[:MARGIN]))
    wave = downsample(raw)[MARGIN // 2 : (MARGIN + len(audio.pcm)) // 2]
    return wave.tobytes(), Tail(
        audio.epoch, start + len(audio.pcm), audio.pcm[-MARGIN:].copy()
    )


def inspect_sink(blocks, audio, handed, rate=24000):
    """Compare actual resampled bytes with one continuous filter per response."""
    correct = []
    decoded = []
    gaps = []
    epoch = None
    next_at = None
    inputs = iter(handed)
    for b, wave in zip(blocks, audio, strict=True):
        if not b["speechSamples"]:
            continue
        e, x = next(inputs)
        if (b["epoch"], b["speechSamples"]) != (e, len(x)):
            raise ValueError("Wrong PCM association")
        skip = b.get("speechOffset", 0) // 2
        if epoch != e:
            correct.append([])
            epoch = e
        else:
            gaps.append(b["at"] + skip - next_at)
        correct[-1].append(x)
        decoded.append(wave[skip : skip + (len(x) + 1) // 2])
        next_at = b["at"] + skip + len(decoded[-1])
    reference = np.concatenate([downsample(np.concatenate(x)) for x in correct])
    observed = np.concatenate(decoded)
    if len(reference) != len(observed) or next(inputs, None) is not None:
        raise ValueError("Truncated or extra PCM at playback")
    error = observed.astype(float) - reference
    return {
        "resample_peak": int(np.max(np.abs(error))),
        "resample_rms": float(np.sqrt(np.mean(error**2))),
        "resample_changed": int(np.count_nonzero(error)),
        "inserted_ms": 1000 * sum(max(0, x) for x in gaps) / rate,
        "overlap_ms": 1000 * sum(max(0, -x) for x in gaps) / rate,
    }
