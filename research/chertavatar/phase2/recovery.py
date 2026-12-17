"""Keep one H100 session alive across cancellations and immediate new replies.

Use distinct generated tones to identify every response. Inject them at the
48 kHz response buffer, bypassing the voice provider and turn detector.
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Old answer cut, gap before next audio arrives, duration of new answer (ms).
# Include fast follow-ups shorter than one model packet and multiple packet joins.
TRIALS = (
    (35, 0, 280),
    (620, 120, 1320),
    (785, 0, 2080),
    (1265, 480, 720),
    (347, 120, 280),
    (635, 0, 1320),
    (555, 480, 2080),
    (1180, 0, 720),
)


def tone(i, ms):
    t = np.arange(48 * ms) / 48000
    return (5300 * np.sin(2 * np.pi * ((150 + 11 * i) * t + 51 * t**2))).astype("<i2")


async def supply(call, label, pcm, epoch):
    t = time.monotonic()
    for j in range(0, len(pcm), 4800):
        await asyncio.sleep(max(0, t + j / 48000 - time.monotonic()))
        if not call.buffer.append(label, epoch, pcm[j : j + 4800]):
            return  # Already cancelled.
    call.buffer.finish(label, epoch)


async def first_packet(call, epoch):
    while True:
        for b in call.blocks:
            if b["epoch"] == epoch and b["speechSamples"]:
                return b["at"]
        await asyncio.sleep(0.01)


def validate(call, epoch, source, muted=None):
    """Check both the original PCM handed off and the bytes left in the VM mix."""
    from research.chertavatar.phase2.audio import downsample

    sent = np.concatenate([x for e, x in call.handed if e == epoch])
    target = source if muted is None else source[: len(sent)]
    if not np.array_equal(sent, target):
        raise ValueError("Replayed, missing or interleaved samples")
    wave = downsample(source)
    heard = 0
    next_at = None
    gaps = 0
    for b, x in zip(call.blocks, call.audio, strict=True):
        if b["epoch"] != epoch or not b["speechSamples"]:
            continue
        if next_at is not None:
            if b["at"] < next_at:
                raise ValueError("Overlap within one response")
            gaps += b["at"] - next_at
        n = b["speechSamples"] // 2
        valid = n if muted is None else min(n, max(0, muted - b["at"]))
        if not np.array_equal(x[:valid], wave[heard : heard + valid]):
            raise ValueError("Decoded signal differs from continuous reference")
        if muted is not None and np.any(x[valid:]):
            raise ValueError("Old audio survived the mute")
        heard += valid
        next_at = b["at"] + len(x)
    if not heard or (muted is None and heard != len(wave)):
        raise ValueError("Missing playback")
    return heard, gaps


async def drive(call, mode, memory, trials=TRIALS):
    await call.started.wait()
    await asyncio.sleep(2.5)
    results = []
    for i, (cut, rest, duration) in enumerate(trials):
        start_gap = call.gaps
        old = tone(2 * i, 3400)
        new = tone(2 * i + 1, duration)
        old_epoch = await call.begin_voice_response("old")
        send = asyncio.create_task(supply(call, "old", old, old_epoch))
        try:
            at = await first_packet(call, old_epoch)
            when = call.origin + at / 24000 + cut / 1000
            await asyncio.sleep(max(0, when - time.monotonic()))
            await call.cancel_media()
            muted = call.muted_at
            if call.buffer.append("old", old_epoch, old[-960:]):
                raise ValueError("Accepted an old late arrival")
        finally:
            send.cancel()
            await asyncio.gather(send, return_exceptions=True)
        await asyncio.sleep(rest / 1000)
        begin = time.monotonic()
        epoch = await call.begin_voice_response("new")
        await supply(call, "new", new, epoch)
        now = await first_packet(call, epoch)
        while call.response_active:
            await asyncio.sleep(0.01)
        if call.discontinuities or now < muted or call.played != len(new):
            raise ValueError("Failed to recover the playout cursor")
        old_n, old_gaps = validate(call, old_epoch, old, muted)
        new_n, new_gaps = validate(call, epoch, new)
        row = {
            "mode": mode,
            "trial": i,
            "cut_ms": cut,
            "rest_ms": rest,
            "reply_ms": duration,
            "old_heard_samples": old_n,
            "new_heard_samples": new_n,
            "cut_error_ms": (muted - at) / 24 - cut,
            "followup_ms": (call.origin + now / 24000 - begin) * 1000,
            "media_gap_ms": (call.gaps - start_gap) / 24,
            "in_speech_gap_ms": (old_gaps + new_gaps) / 24,
            **memory,
        }
        results.append(row)
        print(
            mode, i, round(row["followup_ms"]), row["media_gap_ms"], memory, flush=True
        )
    return results


async def exercise(call, mode, memory, trials=TRIALS):
    call.runner.prepare_idle = mode == "standby7"
    tasks = [
        asyncio.create_task(coro)
        for coro in (
            drive(call, mode, memory, trials),
            call.runner.generate(),
            call.publish(),
            call.play(),
        )
    ]
    try:
        done, _ = await asyncio.wait(
            tasks, timeout=120, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            task.result()
        if tasks[0] not in done:
            raise TimeoutError("Recovery did not finish")
        return tasks[0].result()
    finally:
        call.closed = True
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await call.release_renderer()


async def run(renderer):
    import fixed as f
    import torch
    from renderer import encode_live

    from .pace import Playback
    from .stream import MAX_PENDING

    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for mode in ("stream7", "standby7"):
            mem = {"max_snapshots": 0}
            torch.cuda.reset_peak_memory_stats()

            async def render(*args, mem=mem):
                parts = await loop.run_in_executor(pool, renderer.continuous, *args)
                held = len(renderer.stream.saved) if renderer.stream else 0
                # One sent checkpoint, at most MAX_PENDING queued descendants
                # and two possible alternatives from the most recent render.
                if held > MAX_PENDING + 3:
                    raise ValueError("Exceeded checkpoint bound")
                mem["max_snapshots"] = max(mem["max_snapshots"], held)
                mem["live_mib"] = torch.cuda.memory_allocated() / 2**20
                mem["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
                return parts

            call = Playback("stream7", render, encode_live, 0.0)
            rows = await exercise(call, mode, mem)
            if renderer.stream is not None:
                raise ValueError("Session checkpoint bank was not released")
            for row in rows:
                f.append("recovery.jsonl", dict(row, released_mib=mem["live_mib"]))
            print(mode, dict(call.runner.stats), f.check_temp())
            del call
    f.write(
        "complete.json", {"trials": len(TRIALS) * 2, "phone": False, "release": False}
    )


if __name__ == "__main__":
    import fixed
    import torch
    from renderer import Renderer

    backend = fixed.start()
    with torch.inference_mode(), fixed.sampler(backend, 2):
        fixed.session(backend, "call07", 12029)
        warmed = Renderer.__new__(Renderer)
        warmed.b, warmed.steps = backend, 2
        asyncio.run(run(warmed))
