"""Bounded CPU scheduling screen for a completed pause followed by more speech.

Runs the real continuous producer/publisher with a virtual clock. Render times,
PCM arrivals and transport are synthetic, not measurements of a GPU or a phone.
The experimental policy is loaded in memory; no serving code/config is edited.
"""

import argparse
import asyncio
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import tempfile
import textwrap
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image
from livekit import rtc

from realtime import continuous
from realtime.continuous import ContinuousRunner
from realtime.continuous_trace import ContinuousTrace
from realtime.contracts import FRAME_SAMPLES, SAMPLE_RATE, ResponseBuffer


class VirtualLoop(asyncio.SelectorEventLoop):
    """Reuse the Nov 17 harness's corrected, platform-independent timer clock."""

    def __init__(self):
        self.clock = 0.0
        super().__init__()
        self._clock_resolution = 1e-9

    def time(self):
        return self.clock

    def _run_once(self):
        if not self._ready and self._scheduled:
            self.clock = max(self.clock, self._scheduled[0]._when)
        super()._run_once()


ANCHOR = "if w.buffer.position == 0 and lead <= self.compute_ema + 0.32:"
REPLACEMENT = (
    "if (w.buffer.position == 0 or (w.buffer.epoch, w.buffer.position) == "
    "getattr(w.buffer, 'resumed_boundary', None)) and lead <= self.compute_ema + 0.32:"
)
PROFILES = {
    "trace_like": [1.06],
    "variable": [1.00, 1.14, 1.06, 1.10],
}


def candidate_runner():
    source = textwrap.dedent(inspect.getsource(ContinuousRunner.generate))
    if source.count(ANCHOR) != 1:
        raise RuntimeError(
            "Runner changed; review the candidate before reusing this screen"
        )
    namespace = dict(vars(continuous))
    exec(
        compile(source.replace(ANCHOR, REPLACEMENT), "<resume-policy-screen>", "exec"),
        namespace,
    )
    return type(
        "ResumeBoundaryCandidate",
        (ContinuousRunner,),
        {"generate": namespace["generate"]},
    )


async def scenario(
    loop,
    image,
    *,
    arm,
    profile,
    phase,
    first_seconds,
    mode="completed_pause",
    cancel=False,
):
    events, packets, sources = [], [], []
    worker = Obj(
        closed=False,
        error=None,
        avatar_id="synthetic",
        settings=Obj(avatar_startup_buffer_ms=480, avatar_transition_trace=True),
        catalog=Obj(image=lambda _: image),
        batches=asyncio.Queue(2),
        generation_ready=asyncio.Event(),
        audio=Obj(queued_duration=0),
        generating_epoch=None,
        frames=0,
        speech_frames=0,
        held_frames=0,
        idle_motion_frames=0,
        published_response_samples=0,
        first_chunk_published_at=None,
        first_media_ms=None,
        request_time=None,
        generated_frames=0,
        generation_seconds=0,
        frame_hashes=set(),
    )
    worker.buffer = ResponseBuffer(
        max_pending_seconds=30, on_change=worker.generation_ready.set
    )
    renders = []

    async def generate(audio, **_):
        number = len(renders)
        duration = (
            0.6
            if not number
            else PROFILES[profile][(number - 1) % len(PROFILES[profile])]
        )
        row = dict(
            event="render",
            time=loop.time(),
            duration=duration,
            model_position=audio.sample_start,
            epoch=audio.epoch,
            response=audio.response_id,
        )
        renders.append(row)
        await asyncio.sleep(duration)
        row["completed_at"] = loop.time()
        if row["completed_at"] - row["time"] < duration - 1e-8:
            raise RuntimeError("Virtual GPU finished before its requested duration")
        frames = np.full(
            (len(audio.pcm) // FRAME_SAMPLES, 1, 1, 3), (number % 250) + 1, np.uint8
        )
        return Obj(audio=audio, frames=frames, compute_seconds=duration)

    async def push(frame, pcm):
        epoch, position, speaking = frame.playback_position
        if speaking:
            packets.append(
                dict(time=loop.time(), epoch=epoch, position=position, pcm=pcm.copy())
            )
        await asyncio.sleep(0.04)

    worker.gpu = Obj(
        generate=generate, info={"memory": {"last_stage_ms": {"render": 1020}}}
    )
    worker.sync = Obj(push_pair=push)
    runner = (ContinuousRunner if arm == "control" else candidate_runner())(worker)
    runner.trace = ContinuousTrace(clock=loop.time, capacity=1024)
    runner._record_hashes = AsyncMock()

    async def append_pcm(seconds, marker):
        count = round(seconds * SAMPLE_RATE)
        data = np.full(count, marker, np.int16)
        sources.append(data)
        for offset in range(0, count, 960):
            await asyncio.sleep(0.02)
            assert worker.buffer.append("speech", epoch, data[offset : offset + 960])
        return data

    async def feed():
        nonlocal epoch
        await asyncio.sleep(10 + phase)
        epoch = worker.buffer.begin("speech")
        events.append(
            dict(
                event="segment",
                time=loop.time() + 0.02,
                position=0,
                marker=1000,
                epoch=epoch,
            )
        )
        if mode == "continuous":
            await append_pcm(4.8, 1000)
        else:
            await append_pcm(first_seconds, 1000)
            if mode == "completed_pause":
                # Live closes after 400 ms of received quiet, retained in PCM.
                await append_pcm(0.4, 0)
                worker.buffer.finish("speech", epoch)
                events.append(
                    dict(event="finished_pause", time=loop.time(), epoch=epoch)
                )
                await asyncio.sleep(0.4)
                boundary = worker.buffer.position + len(worker.buffer.samples)
                worker.buffer.resumed_boundary = (epoch, boundary)
                worker.buffer.receiving = True
                worker.generation_ready.set()
            else:
                # A transport stall is NOT proof of a conversational pause.
                await asyncio.sleep(0.8)
                boundary = worker.buffer.position + len(worker.buffer.samples)
            events.append(
                dict(
                    event="segment",
                    time=loop.time() + 0.02,
                    position=boundary,
                    marker=2000,
                    epoch=epoch,
                    old_samples_pending=len(worker.buffer.samples),
                )
            )
            await append_pcm(3.2, 2000)
        await append_pcm(0.4, 0)
        worker.buffer.finish("speech", epoch)
        events.append(dict(event="finished", time=loop.time(), epoch=epoch))
        if cancel:
            # Explicitly cut during publication, not a probabilistic provider turn.
            while not packets:
                await asyncio.sleep(0.01)
            events.append(dict(event="cancel", time=loop.time(), epoch=epoch))
            worker.buffer.cancel()
            runner.record_transition("cancel_requested", counted=True)

    epoch = 0
    tasks = [
        asyncio.create_task(runner.generate()),
        asyncio.create_task(runner.publish()),
        asyncio.create_task(feed()),
    ]
    try:
        await asyncio.sleep(28)
    finally:
        worker.closed = True
        for task in tasks:
            task.cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    failures = [
        type(item).__name__
        for item in outcomes
        if isinstance(item, BaseException)
        and not isinstance(item, asyncio.CancelledError)
    ]
    if failures or worker.error:
        raise RuntimeError((failures, worker.error))
    actual = (
        np.concatenate([item["pcm"] for item in packets])
        if packets
        else np.zeros(0, np.int16)
    )
    expected = np.concatenate(sources)
    cut = next((item["time"] for item in events if item["event"] == "cancel"), None)
    segments = []
    for event in (item for item in events if item["event"] == "segment"):
        onset = next(
            (
                item
                for item in packets
                if item["position"] >= event["position"]
                and event["marker"] in item["pcm"]
            ),
            None,
        )
        segments.append(
            {
                **event,
                "publication": onset["time"] if onset else None,
                "arrival_to_publication_ms": round(
                    (onset["time"] - event["time"]) * 1000, 3
                )
                if onset
                else None,
            }
        )
    exact = np.array_equal(actual, expected[: len(actual)])
    return dict(
        arm=arm,
        profile=profile,
        phase=phase,
        first_seconds=first_seconds,
        mode=mode,
        cancel=cancel,
        held_frames=worker.held_frames,
        max_hold_ms=runner.max_consecutive_holds * 40,
        received_samples=len(actual),
        expected_samples=len(expected),
        exact_pcm_prefix=exact,
        all_speech_delivered=exact and len(actual) == len(expected),
        contiguous_offsets=[item["position"] for item in packets]
        == list(range(0, len(actual), FRAME_SAMPLES)),
        old_speech_after_cancel=sum(item["time"] >= cut for item in packets)
        if cut is not None
        else 0,
        model_positions_contiguous=all(
            b["model_position"] - a["model_position"]
            == (25 if index == 0 else 32) * FRAME_SAMPLES
            for index, (a, b) in enumerate(zip(renders, renders[1:]))
        ),
        pending_speech=dict(runner.pending_speech),
        segments=segments,
        trace=runner.trace.snapshot(),
        events=events,
        renders=renders,
    )


def one(image, **kwargs):
    loop = VirtualLoop()
    try:
        asyncio.set_event_loop(loop)
        with (
            patch.object(continuous, "time", Obj(monotonic=loop.time)),
            patch.object(rtc, "VideoFrame", lambda *args: Obj()),
        ):
            return loop.run_until_complete(scenario(loop, image, **kwargs))
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        scope="Virtual-clock policy screen; not GPU, Live-provider, visual or handset qualification.",
        candidate="Allow native listening generation at an explicit completed-pause boundary, without consuming partial new PCM.",
        source_hashes={
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in [
                __file__,
                "realtime/continuous.py",
                "realtime/contracts.py",
                "realtime/streaming.py",
            ]
        },
        profiles=PROFILES,
        phases=[0, 0.32, 0.64, 0.96],
        first_speech_seconds=[0.4, 1.2],
        resume_gap_seconds=0.8,
        pcm_packet_ms=20,
        frames_per_chunk=[25, 32],
        acceptance="Exact PCM/offsets/history; no stale speech; no added holds or later resumed onset in any paired case.",
    )
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        image = Path(folder) / "reference.png"
        Image.new("RGB", (8, 8)).save(image)
        cases = [
            dict(profile=profile, phase=phase, first_seconds=duration)
            for profile in PROFILES
            for phase in protocol["phases"]
            for duration in protocol["first_speech_seconds"]
        ]
        cases.extend(
            dict(profile="variable", phase=0.32, first_seconds=1.2, mode=mode)
            for mode in ["continuous", "transport_stall"]
        )
        cases.append(
            dict(profile="variable", phase=0.32, first_seconds=1.2, cancel=True)
        )
        for case in cases:
            for arm in ["control", "boundary"]:
                row = one(image, arm=arm, **case)
                rows.append(row)
                with (output / "results.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
    pairs = []
    for control, candidate in zip(rows[::2], rows[1::2]):
        ordinary = control["mode"] == "completed_pause" and not control["cancel"]
        if ordinary:
            pairs.append(
                dict(
                    profile=control["profile"],
                    phase=control["phase"],
                    first_seconds=control["first_seconds"],
                    control_hold_ms=control["max_hold_ms"],
                    candidate_hold_ms=candidate["max_hold_ms"],
                    extra_resumed_onset_ms=round(
                        candidate["segments"][1]["arrival_to_publication_ms"]
                        - control["segments"][1]["arrival_to_publication_ms"],
                        3,
                    ),
                )
            )
    invariant_failures = [
        index
        for index, row in enumerate(rows)
        if not row["exact_pcm_prefix"]
        or not row["contiguous_offsets"]
        or not row["model_positions_contiguous"]
        or row["pending_speech"]
        or row["old_speech_after_cancel"]
        or (not row["cancel"] and not row["all_speech_delivered"])
    ]
    regressions = [
        row
        for row in pairs
        if row["extra_resumed_onset_ms"] > 0.01
        or row["candidate_hold_ms"] > row["control_hold_ms"]
    ]
    summary = dict(
        scope=protocol["scope"],
        paired_cases=len(pairs),
        total_runs=len(rows),
        invariant_failures=invariant_failures,
        pairs=pairs,
        control_hold_median_ms=statistics.median(
            row["control_hold_ms"] for row in pairs
        ),
        candidate_hold_median_ms=statistics.median(
            row["candidate_hold_ms"] for row in pairs
        ),
        extra_resumed_onset_median_ms=statistics.median(
            row["extra_resumed_onset_ms"] for row in pairs
        ),
        regressions=len(regressions),
        decision="rejected"
        if invariant_failures or regressions
        else "eligible_for_further_checks",
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
