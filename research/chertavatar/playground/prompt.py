"""Run a paced voice turn and measure playback entirely on the VM."""

import asyncio
import io
import json
import time
from collections import deque
from fractions import Fraction

import av
import numpy as np
from realtime.continuous import ContinuousTimeline
from realtime.contracts import FRAME_SAMPLES, SAMPLE_RATE
from realtime.streaming import FIRST_FRAMES, NEXT_FRAMES

from call import Call, LocalVoice
from research.chertavatar.phase2.timing import stages
from scipy.signal import resample_poly

RATE = 24000
FRAME = RATE // 25
TICK = RATE // 50
CLOCK = Fraction(1, RATE)


class DeadlineTimeline(ContinuousTimeline):
    """Defer only a new listening block while the first reply is filling."""

    MARGIN = 0.100

    def __init__(self):
        super().__init__()
        self.playable_until = 0.0
        self.costs = deque(maxlen=4)
        self.deferred = set()

    def observe(self, frame, playable_until, cost):
        self.playable_until = playable_until
        # Startup lacks full attention history and underestimates steady cost.
        if frame >= FIRST_FRAMES + NEXT_FRAMES:
            self.costs.append(cost)

    def defer_idle(self, buffer, needed):
        if not self.costs or not len(buffer.samples):
            return False
        # Only count already playable video. Assume real-time arrival and
        # recheck on every audio/clock event so a late provider can't starve us.
        missing = (needed - len(buffer.samples)) / SAMPLE_RATE
        remaining = self.playable_until - time.monotonic()
        if missing + max(self.costs) + self.MARGIN > remaining:
            return False
        self.deferred.add(self.position // FRAME_SAMPLES)
        return True


def voiced(pcm, step):
    """Indices of 20 ms windows over the playground's -46 dBFS threshold."""
    x = np.pad(pcm, (0, -len(pcm) % step)).astype(np.float32).reshape(-1, step)
    return np.flatnonzero(np.mean(x * x, axis=1) > (32768 * 10 ** (-46 / 20)) ** 2)


def prepare_prompt(pcm):
    active = voiced(pcm, 2 * TICK)
    if not len(active):
        raise ValueError("No audible speech")
    end = int(active[-1] + 1) * 2 * TICK
    if end > 20 * 48000:
        raise ValueError("Spoken prompt exceeds 20 seconds")
    return np.pad(pcm[:end], (0, max(0, end - len(pcm))))


def breakdown(end, voice, request, compute, ready, audible):
    """Partition the first audible reply's critical path in seconds."""
    if voice < end:
        # The reply began before the prompt finished. Preserve the signed delay.
        return None
    return {
        "voice": (voice - end) * 1000,
        "wait": (request - voice) * 1000,
        "render": compute * 1000,
        "vm": (ready - request - compute) * 1000,
        "play": (audible - ready) * 1000,
    }


class PacedClip:
    """Feed the same recorded reply on the 20 ms input clock for both arms."""

    def __init__(self, call, pcm):
        self.call = call
        self.pcm = pcm
        self.position = -len(call.prompt)

    async def start(self):
        pass

    async def close(self):
        pass

    def microphone(self, packet):
        start = self.position
        self.position += len(packet) // 2
        if start < 0 or start >= len(self.pcm):
            return
        if start == 0:
            self.epoch = self.call.buffer.begin("fixture")
            self.call.voice_start[self.epoch] = time.monotonic()
        self.call.buffer.append("fixture", self.epoch, self.pcm[start : self.position])
        if self.position >= len(self.pcm):
            self.call.buffer.finish("fixture", self.epoch)


class PromptCall(Call):
    def __init__(self, mode, render, encode, prompt, *, legacy_schedule=False):
        # The demo sink is local. Client transport cannot pace the renderer.
        super().__init__(self, mode, True, render, encode)
        if not legacy_schedule and not self.interruptible:
            self.runner.timeline = DeadlineTimeline()
        self.prompt = prompt
        self.origin = None
        self.started = asyncio.Event()
        self.blocks = []
        self.audio = []
        self.video = bytearray()
        self.end = 0
        self.gaps = 0
        self.voice_start = {}
        self.first_reply = None
        self.detail = None
        self.last_speech = 0
        self.muted_at = None
        self.captions = {}
        self.phase = "Connecting voice"

    async def begin_voice_response(self, response_id):
        epoch = await super().begin_voice_response(response_id)
        self.voice_start[epoch] = time.monotonic()
        return epoch

    async def send_json(self, event):
        # LocalVoice supplies text directly. LiveAgent uses the transcript ledger.
        if event.get("heard"):
            self.captions["user"] = event["heard"]
        if event.get("answer"):
            self.captions["assistant"] = event["answer"]
            self.voice_start[event["epoch"]] = time.monotonic()
        if "cancel" in event and self.origin is not None:
            now = round((time.monotonic() - self.origin) * RATE)
            self.muted_at = now
            for block, pcm in zip(self.blocks, self.audio):
                if len(pcm) and block["at"] + len(pcm) > now:
                    pcm[max(0, now - block["at"]) :] = 0

    async def deliver(self, item, packet, requested):
        size = int.from_bytes(packet[:4], "big")
        meta = json.loads(packet[4 : 4 + size])
        offset = 4 + size
        pcm = np.frombuffer(packet[offset : offset + meta["audioSize"]], "<i2").copy()
        pos = offset + meta["audioSize"]
        for _ in meta["motion"]:
            n = int.from_bytes(packet[pos : pos + 4], "big")
            self.video.extend(packet[pos + 4 : pos + 4 + n])
            pos += 4 + n
        if pos != len(packet):
            raise ValueError("Invalid video packet")
        if meta["epoch"] != self.buffer.epoch:
            pcm.fill(0)
        active = voiced(pcm, TICK) if len(pcm) else []
        now = time.monotonic()
        if self.origin is None:
            self.origin = now
            self.started.set()
        start = max(self.end, round((now - self.origin) * RATE))
        self.gaps += start - self.end
        meta["at"] = start
        if "cpuLagMs" in meta:
            meta["renderStartMs"] = round(
                1000 * (item.batch.render_started - self.origin), 3
            )
            meta["cpuStartMs"] = round(meta["renderStartMs"] + meta.pop("cpuLagMs"), 3)
        self.end = start + len(meta["motion"]) * FRAME
        policy = self.runner.timeline
        if isinstance(policy, DeadlineTimeline):
            policy.observe(
                meta["start"], self.origin + self.end / RATE, now - requested
            )
            meta["deferredIdle"] = meta["start"] in policy.deferred
        self.blocks.append(meta)
        self.audio.append(pcm)
        if len(active):
            self.last_speech = start + int(active[-1] + 1) * TICK
            if self.first_reply is None:
                self.detail = stages(
                    end=self.origin + len(self.prompt) / 48000,
                    voice=self.voice_start[meta["epoch"]],
                    available=(
                        self.arrivals.lookup(item.batch.audio, requested)
                        if item.response_start == 0
                        else None
                    ),
                    requested=requested,
                    compute=item.batch.compute_seconds,
                    encoded=self.encoded_at or now,
                    delivered=now,
                    start=max(now, self.origin + start / RATE),
                    audible=self.origin + (start + int(active[0]) * TICK) / RATE,
                )
                self.first_reply = (
                    start + int(active[0]) * TICK,
                    self.voice_start[meta["epoch"]],
                    requested,
                    item.batch.compute_seconds,
                    now,
                )

    async def drive(self):
        await self.started.wait()
        local = isinstance(self.voice, LocalVoice)
        if local:
            await self.voice.control("start")
        audio = self.prompt[::3] if local else self.prompt
        step = 320 if local else 960
        duration = len(self.prompt) / 48000
        i = 0
        while True:
            if self.error:
                raise RuntimeError(self.error)
            elapsed = time.monotonic() - self.origin
            pos = round(elapsed * RATE)
            block = next(b for b in reversed(self.blocks) if b["at"] <= pos)
            self.progress(
                block["start"] + min(len(block["motion"]), (pos - block["at"]) // FRAME)
            )
            if i < len(audio):
                self.phase = "Speaking prompt"
                self.voice.microphone(audio[i : i + step].tobytes())
            else:
                if local and i == len(audio):
                    await self.voice.control("end")
                self.voice.microphone(bytes(step * 2))
                if self.first_reply:
                    self.phase = "Rendering reply"
                    if (
                        not self.response_active
                        and pos - self.last_speech >= RATE
                        and elapsed >= duration + 1
                    ):
                        return False
                else:
                    self.phase = "Waiting for reply"
                    if elapsed > duration + 20:
                        raise TimeoutError("No voice response")
            if elapsed > duration + 45:
                return True
            i += step
            await asyncio.sleep(max(0, self.origin + i / step / 50 - time.monotonic()))

    async def record(self, voice):
        self.voice = voice
        tasks = []
        try:
            await self.voice.start()
            self.phase = "Starting avatar"
            tasks = [
                asyncio.create_task(fn())
                for fn in (self.drive, self.runner.generate, self.publish)
            ]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if tasks[0] not in done or not self.first_reply:
                raise RuntimeError("Incomplete response")
            truncated = tasks[0].result()
            # Use the same end instant for the audio and video. Exclude queued future blocks.
            length = min(self.end, round((time.monotonic() - self.origin) * RATE))
        finally:
            self.closed = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await self.voice.close()
            finally:
                await self.release_renderer()
        self.phase = "Preparing replay"
        audible, voice, request, compute, ready = self.first_reply
        duration = len(self.prompt) / 48000
        for speaker in ("user", "assistant"):
            text = " ".join(
                row["text"]
                for row in self.transcripts.rows.values()
                if row["speaker"] == speaker
            )
            if text:
                self.captions[speaker] = text
        result = {
            "blocks": [b for b in self.blocks if b["at"] < length],
            "promptMs": duration * 1000,
            "replyMs": audible * 1000 / RATE,
            "delayMs": (audible / RATE - duration) * 1000,
            "stages": self.detail,
            "timing": breakdown(
                self.origin + duration,
                voice,
                request,
                compute,
                ready,
                self.origin + audible / RATE,
            ),
            "gapsMs": self.gaps * 1000 / RATE,
            "fixture": isinstance(self.voice, PacedClip),
            "deadlineScheduling": isinstance(self.runner.timeline, DeadlineTimeline),
            "captions": self.captions,
            "truncated": truncated,
        }
        return result, await asyncio.to_thread(self.movie, length)

    def movie(self, length):
        mix = np.zeros(length, np.float32)
        prompt = resample_poly(self.prompt.astype(np.float32), 1, 2)
        mix[: min(length, len(prompt))] = prompt[:length]
        timestamps = []
        for b, pcm in zip(self.blocks, self.audio):
            start = b["at"]
            if start >= length:
                break
            count = min(length - start, len(pcm))
            mix[start : start + count] += pcm[:count]
            timestamps.extend(
                t
                for t in range(start, start + len(b["motion"]) * FRAME, FRAME)
                if t < length
            )
        return mux(bytes(self.video), timestamps, (mix / 32768).clip(-1, 1))


def mux(video, timestamps, audio):
    """Copy H.264 frames exactly, including gaps in VM presentation time."""
    target = io.BytesIO()
    with (
        av.open(io.BytesIO(video), format="h264") as inp,
        av.open(target, "w", format="mp4") as out,
    ):
        stream = out.add_stream_from_template(inp.streams.video[0])
        stream.time_base = CLOCK
        sound = out.add_stream("aac", rate=RATE)
        sound.layout = "mono"
        sound.bit_rate = 96000
        packets = iter(inp.demux(video=0))
        for index, t in enumerate(timestamps):
            packet = next(packets)
            if not packet.size:
                raise ValueError("Incomplete video")
            packet.stream = stream
            packet.time_base = CLOCK
            packet.pts = packet.dts = t
            packet.duration = (
                timestamps[index + 1] if index + 1 < len(timestamps) else len(audio)
            ) - t
            out.mux(packet)
        for t in range(0, len(audio), 1024):
            frame = av.AudioFrame.from_ndarray(
                audio[None, t : t + 1024], format="fltp", layout="mono"
            )
            frame.sample_rate = RATE
            frame.time_base = CLOCK
            frame.pts = t
            for packet in sound.encode(frame):
                out.mux(packet)
        for packet in sound.encode():
            out.mux(packet)
    return target.getvalue()
