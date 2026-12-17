"""Private WebSocket transport for the demo's continuous generation loop."""

import asyncio
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from protocol import MODELS
from realtime.continuous import ContinuousRunner
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import ResponseBuffer
from realtime.transcripts import TranscriptLedger
from research.chertavatar.phase2 import WINDOWS
from research.chertavatar.phase2.stream import InterruptibleRunner
from research.chertavatar.phase2.timing import ArrivalTimes

VOICE_POOL = ThreadPoolExecutor(max_workers=1)


class Call:
    """Adapt the demo worker interface to the resident research renderer."""

    def __init__(self, socket, mode, h264, render, encode, *, buffered=False):
        self.socket = socket
        self.mode = mode
        self.h264 = h264
        self.render = render
        self.encode = encode
        self.closed = False
        self.error = None
        self.gpu = self
        self.generation_ready = asyncio.Event()
        self.batches = asyncio.Queue(maxsize=2)
        self.arrivals = ArrivalTimes()
        self.encoded_at = None
        self.buffer = ResponseBuffer(on_change=self.audio_changed)
        self.generating_epoch = None
        self.generated_frames = 0
        self.generation_seconds = 0
        self.frame_hashes = set()
        self.transcripts = TranscriptLedger()
        self.camera = SimpleNamespace(generation=0, track_sid=None)
        self.interruptible = mode in WINDOWS
        self.runner = (
            InterruptibleRunner(self) if self.interruptible else ContinuousRunner(self)
        )
        self.continuous_runner = self.runner
        self.requests = {}
        self.sent = 0
        self.played = 0
        self.unplayed = deque()
        self.lead_frames = 18 if buffered else 0
        self.last_input = time.monotonic()
        self.last_progress = self.last_input
        self.voice = None

    def audio_changed(self):
        self.arrivals.observe(self.buffer, time.monotonic())
        if self.interruptible:
            self.runner.cancel()
        self.generation_ready.set()

    async def release_renderer(self):
        if self.interruptible:
            await self.render(None, self.mode, False, False, 0, self.runner.session)

    @staticmethod
    def _hash_frames(frames):
        return {hashlib.sha256(frame).digest() for frame in frames}

    @property
    def response_active(self):
        e = self.buffer.epoch
        return (
            self.buffer.active
            or self.generating_epoch == e
            or self.runner.pending_speech[e] > 0
            or bool(self.unplayed)
        )

    def estimated_played_ms(self):
        return self.played // 48

    server_played_ms = estimated_played_ms

    async def cancel_media(self, *, count=True):
        self.buffer.cancel()
        self.unplayed.clear()
        self.played = 0
        self.runner.record_transition("cancel_requested", counted=count)
        await self.socket.send_json({"cancel": self.buffer.epoch})

    async def begin_voice_response(self, response_id):
        await self.cancel_media(count=False)
        return self.buffer.begin(response_id)

    async def generate(self, audio, *, continuous):
        assert continuous
        first = audio.sample_start == 0
        speaking = audio.response_id != "idle"
        onset = speaking and self.buffer.position <= len(audio.pcm)
        last = 0
        if speaking and not self.buffer.active:
            last = (self.buffer.position - 1) % len(audio.pcm) + 1
        requested = time.monotonic()
        self.arrivals.request(audio, requested)
        self.requests[audio.sample_start] = (self.mode, requested)
        return await self.render(audio, self.mode, first, onset, last)

    def progress(self, tick, underrun=False):
        # Direct playback reports only real playback progress to the demo runner.
        # Buffered playback adds a bounded estimate for transport and jitter.
        if not isinstance(tick, int) or tick < 0 or tick > self.sent:
            raise ValueError("Invalid playback receipt")
        if underrun and self.lead_frames:
            self.lead_frames = min(42, self.lead_frames + 8)
        target = min(self.sent, tick + self.lead_frames) * FS
        if self.interruptible:
            # A jitter reserve is not a playback receipt and must not force a commit.
            target = tick * FS
            if self.runner.receipt_gate is not None:
                self.runner.receipt_gate.observe(tick, time.monotonic(), underrun)
            self.runner.changed.set()
        if target > self.runner.published:
            self.runner.published = target
            self.last_progress = time.monotonic()
            self.generation_ready.set()
        while self.unplayed:
            start, offset, n = self.unplayed[0]
            heard = max(0, min(n, (tick - start) * FS))
            if heard:
                self.played = max(self.played, offset + heard)
                self.transcripts.advance(self.buffer.epoch, self.played)
            if heard < n:
                break
            self.unplayed.popleft()

    async def publish(self):
        if self.interruptible:
            return await self.runner.publish()
        previous = None
        while True:
            item = await self.batches.get()
            self.generation_ready.set()
            a = item.batch.audio
            mode, requested = self.requests.pop(a.sample_start)
            # The demo normally drops cancelled speech batches. This diagnostic
            # publisher keeps every frame and cancels only the corresponding sound.
            packet, previous = await asyncio.to_thread(
                self.encode, item, previous, self.h264, mode
            )
            self.encoded_at = time.monotonic()
            start = a.sample_start // FS
            assert self.sent == start
            self.sent += len(item.batch.frames)
            if item.speech_samples:
                if a.epoch == self.buffer.epoch:
                    self.unplayed.append(
                        (start, item.response_start, item.speech_samples)
                    )
                    self.transcripts.published(
                        a.epoch, item.response_start + item.speech_samples
                    )
                self.runner.pending_speech[a.epoch] -= 1
                if not self.runner.pending_speech[a.epoch]:
                    del self.runner.pending_speech[a.epoch]
            await self.deliver(item, packet, requested)

    async def deliver(self, item, packet, requested):
        await self.socket.send_bytes(packet)

    async def receive(self):
        while True:
            msg = await self.socket.receive()
            if msg["type"] == "websocket.disconnect":
                return
            self.last_input = time.monotonic()
            pcm = msg.get("bytes")
            if pcm is not None:
                # Four 20 ms frames. Local ASR consumes 16 kHz and GPT-Live
                # uses the same 48 kHz input contract as the demo worker.
                size = 640 if isinstance(self.voice, LocalVoice) else 1920
                if len(pcm) == 0:
                    pcm = bytes(
                        4 * size
                    )  # explicit silence, never inferred from packet loss
                if len(pcm) != 4 * size:
                    raise ValueError("Invalid microphone packet")
                for i in range(0, len(pcm), size):
                    self.voice.microphone(pcm[i : i + size])
                continue
            event = json.loads(msg["text"])
            if "played" in event:
                self.progress(event["played"], event.get("underrun") is True)
            elif event.get("mode") in MODELS and event["mode"] != "prior":
                # Changing cursor layout in mid-call would mix incompatible states.
                if not self.interruptible and event["mode"] not in WINDOWS:
                    self.mode = event["mode"]
            elif isinstance(self.voice, LocalVoice):
                await self.voice.control(event.get("mic"))

    async def watch(self):
        revision = -1
        while True:
            if self.error:
                raise RuntimeError(self.error)
            if time.monotonic() - min(self.last_input, self.last_progress) > 20:
                raise TimeoutError("Audio or playback lost")
            if (
                not isinstance(self.voice, LocalVoice)
                and revision != self.transcripts.revision
            ):
                revision = self.transcripts.revision
                rows = {r["speaker"]: r["text"] for r in self.transcripts.rows.values()}
                await self.socket.send_json(
                    {"heard": rows.get("user", ""), "answer": rows.get("assistant", "")}
                )
            await asyncio.sleep(0.15)

    async def run(self, conversation, settings):
        if settings:
            from gpt_live_trial.agent import LiveAgent

            self.voice = LiveAgent(settings, self)
        else:
            self.voice = LocalVoice(self, conversation)
        tasks = []
        try:
            await self.voice.start()
            self.last_progress = self.last_input = time.monotonic()
            await self.socket.send_json({"ready": True})
            tasks = [
                asyncio.create_task(fn())
                for fn in (self.runner.generate, self.publish, self.receive, self.watch)
            ]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if self.error:
                raise RuntimeError(self.error)
        finally:
            self.closed = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await self.voice.close()
            finally:
                await self.release_renderer()


class LocalVoice:
    """Feed the same demo buffer from the VM speech stack when GPT-Live is off."""

    def __init__(self, call, models):
        self.call = call
        self.models = models
        self.history = deque(maxlen=6)
        self.preroll = deque(maxlen=12)
        self.recording = None
        self.pending = None
        self.next_pair = None
        self.task = None

    async def start(self):
        pass

    def microphone(self, pcm):
        if self.recording is None:
            self.preroll.append(pcm)
        elif len(self.recording) < 1000:
            self.recording.append(pcm)

    async def control(self, action):
        if action == "start":
            await self.close()
            self.recording = list(self.preroll)
            if self.pending and not self.call.played and len(self.pending) < 930:
                self.recording = self.pending + self.recording
            if self.next_pair and self.call.played:
                self.history.append(self.next_pair)
            self.next_pair = None
            self.pending = None
            self.preroll.clear()
            await self.call.cancel_media()
        elif action == "mute":
            self.recording = None
            self.preroll.clear()
        elif action == "end" and self.recording:
            self.pending = self.recording
            self.recording = None
            self.task = asyncio.create_task(self.respond(b"".join(self.pending)))

    async def respond(self, raw):
        call = self.call
        try:
            text = await asyncio.get_running_loop().run_in_executor(
                VOICE_POOL, self.models.listen, raw
            )
            if not text:
                await call.socket.send_json({"retry": True})
                return
            await call.socket.send_json({"heard": text, "answer": ""})
            answer = await asyncio.get_running_loop().run_in_executor(
                VOICE_POOL, self.models.reply, list(self.history), text
            )
            reply = await asyncio.get_running_loop().run_in_executor(
                VOICE_POOL, self.models.speak, answer
            )
            if not 0 < len(reply) <= 20 * 48000:
                raise ValueError("Voice duration out of range")
            self.next_pair = (text, answer)
            call.buffer.replace("reply", reply)
            await call.socket.send_json({"answer": answer, "epoch": call.buffer.epoch})
        except Exception as exc:  # noqa: BLE001 - signal worker failure without logging speech
            call.error = f"Local voice failed ({type(exc).__name__})"

    async def close(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
