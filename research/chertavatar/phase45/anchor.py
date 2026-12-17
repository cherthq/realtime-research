"""One-process test of how the published offline renderer assigns sound to chunks."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

SHA = "d95a954838594947e9d6ebf496fda60cdcafad1bbf43e4a05ab9af2d65af0d34"
LEAD = {"stock": None, "zero": 0, "five": 5, "seven": 7}


def boundaries(codes, n, size, mode):
    """The first visual code represents one image, the rest represent eight."""
    if n != (codes - 1) * 8 + 1 or codes < 2 or size != 4:
        raise ValueError("Expected the exact 8-to-1 grid and a lead frame")
    if mode not in LEAD:
        raise ValueError("Unsupported endpoint schedule")
    pairs = []
    lead = LEAD[mode]
    for first in range(0, codes, size):
        last = min(first + size, codes)
        if last == codes:
            end = n
        elif lead is None:
            end = (n * last + codes - 1) // codes
        else:
            end = last * 8 - 7 + lead
        start = pairs[-1][1] if pairs else 0
        if not 0 <= start < end <= n:
            raise ValueError("Empty or out-of-range interval")
        pairs.append((start, end))
    return pairs


def install(mode):
    import torch
    from ltx_pipelines.utils import autoregressive as ar

    if hashlib.sha256(Path(ar.__file__).read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Unexpected upstream autoregressive module")
    expected = ar.build_aligned_audio_chunk_ranges
    destination = Path("endpoints.json")

    def assign(video_chunk_ranges, *, total_video_frames, total_audio_steps):
        k, n = total_video_frames, total_audio_steps
        if (k, n) != (251, 2001) or video_chunk_ranges != [
            (i, min(i + 4, k)) for i in range(0, k, 4)
        ]:
            raise ValueError(f"Expected 251 codes and 2001 audio steps, got {k}, {n}")
        if destination.exists():
            raise ValueError("Unexpected second generation")
        stock = expected(video_chunk_ranges, total_video_frames=k, total_audio_steps=n)
        if stock != boundaries(k, n, 4, "stock"):
            raise RuntimeError("Release boundaries changed")
        actual = boundaries(k, n, 4, mode)
        destination.write_text(
            json.dumps(dict(original=stock, used=actual, mode=mode)) + "\n"
        )
        return actual

    class Rested(ar.tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.total != 252:
                raise ValueError("Wrong solver steps")
            self.finished_updates = 0

        def update(self, n=1):
            if n != 1:
                raise ValueError("Only one solver step is expected")
            self.finished_updates += n
            if self.finished_updates % 4 == 0:
                torch.cuda.synchronize()
                time.sleep(0.45)
            return super().update(n)

        def close(self):
            if getattr(self, "finished_updates", None) == 252:
                Path("rests.json").write_text('{"rests":63,"seconds":0.45}\n')
            super().close()

    ar.tqdm = Rested
    ar.build_aligned_audio_chunk_ranges = assign
