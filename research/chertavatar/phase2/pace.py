"""Replay saved packets through LiveAgent, H100, encoder and VM playout.

No API session is started. Optional MP4s contain private audio.
"""

import argparse
import asyncio
import gc
import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import fixed as f
import numpy as np
import torch
from inputs import ROOT, digest
from prompt import FRAME, RATE, PromptCall
from research.chertavatar.phase2.audio import MatchedPCM, inspect_sink
from research.chertavatar.phase2.timing import CutClock
from research.chertavatar.phase2.traces import load


class Playback(PromptCall):
    def __init__(self, mode, render, encode, mark):
        # The marker is an offset on the VM clock. No microphone is opened.
        super().__init__(
            # Keep the offline control on the same scheduler used to collect the tables.
            mode,
            render,
            encode,
            np.zeros(round(mark * 48000), dtype=np.int16),
            legacy_schedule=True,
        )
        self.mark = mark
        self.source = []
        self.handed = []
        self.discontinuities = []
        self.trace = []
        self.picture_hashes = []
        self.picture_sizes = []
        self.audio_cursor = {}
        self.playback_cut = None
        self.cut_clock = CutClock()
        self.playout_polls = []
        self.collections = []
        self.collection_start = None

    def _collection(self, event, info):
        # Observe pauses without changing collection behaviour on the GPU host.
        now = time.monotonic()
        if event == "start":
            self.collection_start = now
        elif self.collection_start is not None:
            self.collections.append((self.collection_start, now))
            self.collection_start = None

    async def deliver(self, item, packet, requested):
        a = item.batch.audio
        n = item.speech_samples
        before = self.end
        if n:
            if a.epoch != self.buffer.epoch:
                self.discontinuities.append("stale")
            else:
                if item.response_start != self.audio_cursor.get(a.epoch, 0):
                    self.discontinuities.append("response offset")
                self.audio_cursor[a.epoch] = item.response_start + n
                skip = getattr(item, "speech_offset", 0)
                self.handed.append((a.epoch, a.pcm[skip : skip + n].copy()))
        previous = len(self.video)
        await super().deliver(item, packet, requested)
        if self.first_reply is not None:
            self.cut_clock.audible_at(self.origin + self.first_reply[0] / RATE)
        self.picture_hashes.append(
            hashlib.sha256(memoryview(self.video)[previous:]).hexdigest()
        )
        self.picture_sizes.append(len(self.video) - previous)
        b = self.blocks[-1]
        self.trace.append(
            [
                b["start"],
                len(b["motion"]),
                n,
                b["at"],
                b["at"] - before,
                b["ms"],
                a.epoch,
            ]
        )

    async def play(self):
        await self.started.wait()
        while True:
            now = time.monotonic()
            self.playout_polls.append(now)
            pos = round((now - self.origin) * RATE)
            b = next(b for b in reversed(self.blocks) if b["at"] <= pos)
            self.progress(b["start"] + min(len(b["motion"]), (pos - b["at"]) // FRAME))
            await asyncio.sleep(0.01)

    async def drive_trace(self, trace, agent, cut_ms):
        await self.started.wait()
        end = self.origin + self.mark
        actual = []
        for t, data in trace.chunks:
            if await self.cut_clock.cut_before(end + t, cut_ms):
                # Stop feeding the discarded answer. This probes the consumer
                # path after the provider has confirmed cancellation.
                self.playback_cut = time.monotonic()
                await self.cancel_media()
                # Include a complete switch back to listening. The old path
                # can enqueue additional cancelled speech even after muting.
                for _ in range(250):
                    now = (time.monotonic() - self.origin) * RATE
                    if self.muted_at is not None and any(
                        not b["speechSamples"] and self.muted_at <= b["at"] <= now
                        for b in self.blocks
                    ):
                        break
                    await asyncio.sleep(0.02)
                break
            now = time.monotonic()
            actual.append((now - end - t) * 1e3)
            await agent._audio(data, received_at=now)
        if cut_ms is not None and not self.playback_cut:
            raise ValueError("Cut falls beyond captured stream")
        limit = end + 20
        while (
            not self.first_reply
            or self.response_active
            or time.monotonic() - self.origin < self.last_speech / RATE + 0.3
        ):
            if time.monotonic() > limit:
                raise TimeoutError("VM response did not finish")
            await asyncio.sleep(0.02)
        return actual

    async def measure(self, trace, matched, cut_ms=None, save=None):
        from gpt_live_trial.agent import LiveAgent

        self.voice = agent = LiveAgent(SimpleNamespace(), self)
        agent.out_resampler = MatchedPCM(agent.out_resampler, matched)
        append = agent._append

        def capture(x):
            self.source.append((self.buffer.epoch, x.copy()))
            append(x)

        agent._append = capture
        launched = time.monotonic()
        tasks = [
            asyncio.create_task(coro)
            for coro in (
                self.drive_trace(trace, agent, cut_ms),
                self.runner.generate(),
                self.publish(),
                self.play(),
            )
        ]
        gc.callbacks.append(self._collection)
        try:
            done, _ = await asyncio.wait(
                tasks, timeout=36, return_when=asyncio.FIRST_COMPLETED
            )
            for t in done:
                t.result()
            if tasks[0] not in done or not self.first_reply:
                raise RuntimeError("Incomplete VM turn")
            delays = tasks[0].result()
            duration = min(self.end, round((time.monotonic() - self.origin) * RATE))
        finally:
            gc.callbacks.remove(self._collection)
            self.closed = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.release_renderer()
        if save:
            if trace.caller is not None:
                if len(trace.caller) > len(self.prompt):
                    raise ValueError("Not enough room to replay the full caller prompt")
                self.prompt[-len(trace.caller) :] = trace.caller
            save.write_bytes(await asyncio.to_thread(self.movie, duration))
        if cut_ms is None and agent.out_resampler.index != len(matched):
            raise ValueError("Replay consumed a partial conversion bank")
        expected = np.concatenate([x for _, x in self.source])
        sent = np.concatenate([x for _, x in self.handed])
        clean = np.array_equal(
            expected[: len(sent)] if cut_ms is not None else expected, sent
        )
        audible, voice, requested, compute, delivered = self.first_reply
        result = {
            "marker_ms": self.mark * 1000,
            # Warm renderer, scheduling start to first encoded packet on the
            # local sink. This excludes real network and phone connection.
            "video_ready_ms": (self.origin - launched) * 1000,
            "livekit_rounding_peak": agent.out_resampler.peak,
            "delay_ms": (audible / RATE - self.mark) * 1000,
            "voice_ms": (voice - self.origin - self.mark) * 1000,
            "context_slot_ms": (requested - voice) * 1000,
            "compute_ms": compute * 1000,
            "delivery_ms": (delivered - requested - compute) * 1000,
            "play_ms": (audible / RATE + self.origin - delivered) * 1000,
            "stages": self.detail,
            "gaps_ms": self.gaps * 1000 / RATE,
            "arrival_jitter_p95": float(np.percentile(delays, 95)),
            "max_poll_interval_ms": max(np.diff(self.playout_polls), default=0) * 1000,
            "max_collection_ms": max((b - a for a, b in self.collections), default=0)
            * 1000,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "available_samples": len(expected),
            "sent_samples": len(sent),
            "sent_sha": f.hasharr(sent),
            "input_sha": f.hasharr(expected),
            "exact": bool(clean),
            "errors": self.discontinuities,
            "stats": dict(getattr(self.runner, "stats", {})),
            "dispatch_ms": self.runner.roundtrip_seconds * 1000,
            "events": list(getattr(self.runner, "events", [])),
            "packets": self.trace,
            "video_digests": self.picture_hashes,
            "video_bytes": self.picture_sizes,
            "cut_ms": cut_ms,
        }
        if self.playback_cut is None:
            result.update(inspect_sink(self.blocks, self.audio, self.handed))
            if trace.answer_bounds is not None:
                # Include +/- one 20 ms energy bin around the source annotation.
                lo, hi = trace.answer_bounds
                result["answer_ms"] = [
                    result["delay_ms"] + 1000 * lo - 20,
                    result["delay_ms"] + 1000 * hi + 20,
                ]
        if self.playback_cut is not None:
            pos = round((self.playback_cut - self.origin) * RATE)
            planned = self.origin + audible / RATE + cut_ms / 1000
            result["collection_at_cut_ms"] = 1000 * sum(
                max(0.0, min(self.playback_cut, b) - max(planned, a))
                for a, b in self.collections
            )
            muted = self.muted_at
            if muted is None or muted < pos:
                raise ValueError("Missing mute boundary")
            after = [
                b["at"]
                for b in self.blocks
                if not b["speechSamples"] and b["at"] >= pos
            ]
            tail = [
                (b["at"] + len(x) - pos, x[max(0, muted - b["at"]) :])
                for b, x in zip(self.blocks, self.audio, strict=True)
                if b["speechSamples"] and b["at"] + len(x) > pos
            ]
            result.update(
                cut_error_ms=(pos - audible) / RATE * 1000 - cut_ms,
                mute_dispatch_ms=(muted - pos) / RATE * 1000,
                idle_ms=1000 * (min(after) - pos) / RATE if after else None,
                stale_video_ms=1000 * max((s for s, _ in tail), default=0) / RATE,
                residual_peak=int(
                    max(
                        (np.max(abs(x.astype(float))) for _, x in tail if len(x)),
                        default=0,
                    )
                ),
            )
        if not clean:
            raise RuntimeError("Missing or repeated response PCM")
        return result


async def run(args, renderer, traces, variants=None, encoders=None, tune=None):
    from renderer import encode_live

    loop = asyncio.get_running_loop()
    matched = {key: [] for key in traces}
    if args.compare_pcm:
        from research.chertavatar.phase2.matched import restore

        matched = restore(f.ROOT.parent / args.compare_pcm, traces)
    rng = random.Random(1412)
    total = 0
    with ThreadPoolExecutor(max_workers=1) as pool:

        async def render(*values):
            return await loop.run_in_executor(pool, renderer.continuous, *values)

        # Let optional replay policies submit immutable preparation to the
        # same serial owner, never to the audio / scheduling event loop.
        render.submit = pool.submit
        for phase in args.phases:
            for name in args.traces:
                methods = list(args.methods)
                rng.shuffle(methods)
                for label in methods:
                    mode, renderer.stream_factory = (variants or {}).get(
                        label, (label, None)
                    )
                    torch.cuda.reset_peak_memory_stats()
                    # 3.64 differs from the pilot's 2.36 by one native block.
                    # A leading phase >= 8 leaves room for all spoken prompts.
                    call = Playback(
                        "stream7"
                        if mode
                        in {
                            "queue7",
                            "noabort7",
                            "inset7",
                            "cue7",
                            "standby7",
                            "guarded7",
                        }
                        else mode,
                        render,
                        (encoders or {}).get(label, encode_live),
                        3.64 + phase * 0.04,
                    )
                    if mode == "queue7":
                        call.runner.allow_replacement = False
                    if mode == "noabort7":
                        call.runner.preempt = False
                    if mode == "inset7":
                        call.runner.max_listen = 8
                    if mode == "cue7":
                        call.runner.listening_cues = True
                    if mode in {"standby7", "guarded7"}:
                        call.runner.prepare_idle = True
                    if mode == "guarded7":
                        # The 80 ms variant failed the delivery-spike screen.
                        call.runner.continuation_lead = 3
                        call.runner.deadline_guard = True
                    if tune:
                        tune(label, call.runner)
                    movie = (
                        ROOT / f"{name}-{phase}-{label}.mp4"
                        if args.movie and phase == args.phases[0]
                        else None
                    )
                    cut = (
                        args.cut_ms[args.phases.index(phase) % len(args.cut_ms)]
                        if args.cut_ms
                        else None
                    )
                    res = await call.measure(traces[name], matched[name], cut, movie)
                    if args.keep_video:
                        # Research sink only. Save the existing encoded packet
                        # stream after all timing and cancellation checks.
                        with (ROOT / f"{name}-{phase}-{label}.h264").open("xb") as fp:
                            fp.write(call.video)
                    if args.keep_sink:
                        data = np.concatenate(call.audio)
                        res["sink_sha"] = f.hasharr(data)
                        res["sink_len"] = len(data)
                        with (ROOT / f"{name}-{phase}-{label}.pcm").open("xb") as fp:
                            fp.write(data.tobytes())
                    if hasattr(call, "score_wire"):
                        res["wire_seams"] = call.score_wire(call)
                    f.append(
                        "playback.jsonl",
                        {"name": name, "phase": phase, "mode": label, **res},
                    )
                    total += 1
                    print(
                        total,
                        name,
                        phase,
                        label,
                        round(res["delay_ms"]),
                        round(res["gaps_ms"], 2),
                        res["stats"],
                        f.check_temp() if total % 4 == 0 else "",
                    )
                    del call
    if args.save_pcm:
        from research.chertavatar.phase2.matched import save

        save(f.ROOT, matched)
    f.write("complete.json", {"turns": total, "phone": False, "release": False})


def main(*, extra=(), prepare=None, encoders=None, tune=None, argv=None, steps=2):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, help="Folder containing private receipt captures"
    )
    parser.add_argument("--methods", nargs="+", default=["two", "stream7"])
    parser.add_argument("--phases", type=int, nargs="+", default=[0, 8, 16, 24])
    parser.add_argument(
        "--traces", nargs="+", default=["a", "b", "answer", "search", "math"]
    )
    parser.add_argument("--cut-ms", type=int, nargs="+")
    pcm = parser.add_mutually_exclusive_group()
    pcm.add_argument("--save-pcm", action="store_true")
    pcm.add_argument("--compare-pcm", metavar="JOB")
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--keep-video", action="store_true")
    parser.add_argument(
        "--keep-sink",
        action="store_true",
        help="Save private rendered playback audio alongside encoded frames",
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.compare_pcm is not None and not args.compare_pcm.isalnum():
        parser.error("Use an existing local run name")
    if (args.compare_pcm or args.save_pcm) and args.cut_ms:
        parser.error("Cross-process comparison requires whole replies")
    if not args.root and args.traces != ["pulse"]:
        parser.error("Provide --root for saved traces or choose --traces pulse")
    if len(set(args.traces)) != len(args.traces) or len(set(args.methods)) != len(
        args.methods
    ):
        parser.error("Duplicate traces or methods")
    if (
        set(args.methods)
        - set(extra)
        - {
            "two",
            "temporary",
            "queue7",
            "noabort7",
            "stream7",
            "paired7",
            "inset7",
            "cue7",
            "standby7",
            "guarded7",
            "stream3",
            "stream0",
        }
    ):
        parser.error("Unknown replay method")
    if any(not 0 <= n < 32 for n in args.phases) or len(set(args.phases)) != len(
        args.phases
    ):
        parser.error("Need distinct phases from 0 to 31")
    if args.cut_ms and any(n <= 0 for n in args.cut_ms):
        parser.error("Cut offsets must be positive")
    from gpt_live_trial.agent import LiveAgent
    from renderer import Renderer

    assert LiveAgent is not None
    traces = {n: load(args.root, n) for n in args.traces}
    if args.movie and args.phases[0] < 8 and "search" in traces:
        parser.error("Use a first phase of at least 8 to fit the search recording")
    f.write(
        "protocol.json",
        {
            "sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
            "traces": {
                n: {
                    "pcm": t.path_hash,
                    "arrivals": t.arrival_hash,
                    "marker": t.marker,
                    "offset": t.offset,
                    "answer_bounds": t.answer_bounds,
                    "n": len(t.chunks),
                }
                for n, t in traces.items()
            },
            "methods": args.methods,
            "resolution": [f.WIDTH, f.HEIGHT],
            "window_steps": steps,
            "guarded7_reserve_ms": 120 if "guarded7" in args.methods else None,
            "phases": args.phases,
            "cut_ms": args.cut_ms,
            "save_pcm": args.save_pcm,
            "compare_pcm": args.compare_pcm,
            "keep_video": args.keep_video,
        },
    )
    print("inputs verified", list(traces))
    if args.verify_only:
        return
    if (
        steps not in (2, 4)
        or steps == 4
        and (not prepare or set(args.methods) - set(extra))
    ):
        raise ValueError("Register four-step renderers explicitly")
    b = f.start()
    with torch.inference_mode(), f.sampler(b, steps):
        f.session(b, "call07", 12029)
        # Same renderer entry point without a second model load, ASR or TTS.
        renderer = Renderer.__new__(Renderer)
        renderer.b, renderer.steps = b, steps
        renderer.window_steps = steps
        variants = prepare(b) if prepare else None
        asyncio.run(run(args, renderer, traces, variants, encoders, tune))


if __name__ == "__main__":
    main()
