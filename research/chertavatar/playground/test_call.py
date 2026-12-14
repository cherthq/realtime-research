"""Exercise real demo scheduling with in-memory media, no GPU or provider calls."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import live_voice
from call import Call, LocalVoice
from protocol import BLOCK
from realtime.contracts import FRAME_SAMPLES as FS
from realtime.contracts import HEIGHT, WIDTH
from realtime.streaming import GeneratedBatch


class Calls(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.out = asyncio.Queue()
        self.socket = AsyncMock()
        self.socket.send_bytes = self.out.put
        self.call = Call(
            self.socket, "two", True, self.render, lambda item, *_: (item, None)
        )
        self.started = []

    async def render(self, audio, mode, first, onset, last):
        self.started.append((first, mode, onset, last))
        frames = np.zeros((len(audio.pcm) // FS, HEIGHT, WIDTH, 3), np.uint8)
        return GeneratedBatch(audio, frames, 0.6)

    async def next_block(self):
        item = await asyncio.wait_for(self.out.get(), 2)
        self.call.progress(item.batch.audio.sample_start // FS + len(item.batch.frames))
        return item

    async def test_continuous_through_silence_and_switch(self):
        call = self.call
        tasks = [asyncio.create_task(f()) for f in (call.runner.generate, call.publish)]
        try:
            sequence = [await self.next_block()]
            call.mode = "stop"
            call.buffer.replace("example", np.ones(35 * FS, dtype=np.int16))
            for _ in range(6):
                sequence.append(await self.next_block())
            counts = [item.speech_samples // FS for item in sequence]
            start = counts.index(32)
            self.assertEqual(counts[start : start + 3], [32, 3, 0])
            self.assertEqual(
                [item.batch.audio.sample_start // FS for item in sequence],
                [0] + [25 + i * BLOCK for i in range(len(sequence) - 1)],
            )
            self.assertEqual(sum(first for first, *_ in self.started), 1)
            self.assertEqual(self.started[start + 1], (False, "stop", False, 3 * FS))
            self.assertFalse(call.error)
        finally:
            call.closed = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_interrupt_drops_pending_speech_and_preserves_timeline(self):
        call = self.call
        voice = LocalVoice(call, None)
        call.buffer.replace("example", np.ones(45 * FS, dtype=np.int16))
        speech, _, _ = call.runner.timeline.take(call.buffer)
        await voice.control("start")
        idle, _, size = call.runner.timeline.take(call.buffer)
        self.assertFalse(size)
        self.assertFalse(idle.pcm.any())
        self.assertGreater(idle.epoch, speech.epoch)
        self.assertEqual(idle.sample_start, speech.sample_start + len(speech.pcm))
        self.socket.send_json.assert_awaited_once_with({"cancel": idle.epoch})

    async def test_cancel_preserves_in_flight_video(self):
        call = self.call
        call.buffer.replace("speech", np.ones(32 * FS, dtype=np.int16))

        async def interrupted(*args):
            batch = await self.render(*args)
            if args[2]:
                await call.cancel_media()
            return batch

        call.render = interrupted
        tasks = [asyncio.create_task(f()) for f in (call.runner.generate, call.publish)]
        try:
            stale = await self.next_block()
            self.assertEqual(stale.batch.audio.sample_start, 0)
            self.assertEqual(stale.speech_samples, 25 * FS)
            self.assertLess(stale.batch.audio.epoch, call.buffer.epoch)
            self.assertFalse(call.unplayed)
            idle = await self.next_block()
            self.assertEqual(idle.batch.audio.sample_start, 25 * FS)
            self.assertFalse(idle.speech_samples)
        finally:
            call.closed = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_voice_preview_sink_offline(self):
        from gpt_live_trial.agent import LiveAgent
        from realtime.config import Settings

        agent = LiveAgent(Settings(_env_file=None), self.call)
        agent.microphone(bytes(1920))
        self.assertEqual(agent.input.qsize(), 1)
        await agent._begin()
        agent._append(np.ones(48 * FS, dtype=np.int16))
        self.assertTrue(self.call.response_active)
        agent._finish_audio_tail()
        await agent._cut()
        self.assertFalse(self.call.response_active)

    async def test_direct_playback_never_reports_unplayed_frames(self):
        self.call.sent = 89
        for tick in (0, 19, 25, 26, 57, 89):
            self.call.progress(tick, underrun=True)
            self.assertEqual(self.call.runner.published, tick * FS)

    async def test_extra_buffer_is_bounded_and_opt_in(self):
        call = Call(self.socket, "two", True, self.render, None, buffered=True)
        call.sent = 89
        call.progress(1)
        self.assertEqual(call.runner.published, 19 * FS)
        for _ in range(8):
            call.progress(25, underrun=True)
        self.assertEqual(call.runner.published, (25 + 42) * FS)
        call.progress(81)
        self.assertEqual(call.runner.published, call.sent * FS)

    async def test_playback_cannot_run_ahead(self):
        with self.assertRaises(ValueError):
            self.call.progress(self.call.sent + 1)


class VoiceSetup(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.key = Path(directory.name) / "chert/playground.key"
        self.enterContext(patch.object(live_voice, "KEY", self.key))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("CHERT_PLAYGROUND_VOICE", None)

    async def test_verified_switch(self):
        self.assertEqual(live_voice.provider(), "local")
        socket = AsyncMock()
        socket.recv.return_value = json.dumps(
            {"type": "session.started", "session": {"model": "gpt-live-1.1"}}
        )
        socket.__aiter__.return_value = [json.dumps({"type": "session.closed"})]
        with patch("gpt_live_trial.agent.connect", new=AsyncMock(return_value=socket)):
            await live_voice.enable("test-only")
        events = [json.loads(c.args[0]) for c in socket.send.await_args_list]
        self.assertEqual(
            [e["type"] for e in events], ["session.start", "session.close"]
        )
        self.assertEqual(events[0]["session"]["audio"]["output"]["voice"], "marin")
        self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        self.assertEqual(live_voice.provider(), "gpt-live")
        settings = live_voice.live_settings()
        self.assertEqual(settings.openai_api_key.get_secret_value(), "test-only")
        self.assertFalse(settings.camera_vision or settings.web_search_enabled)
        os.environ["CHERT_PLAYGROUND_VOICE"] = "local"
        self.assertEqual(live_voice.provider(), "local")

    async def test_rejection_leaves_local_active(self):
        socket = AsyncMock()
        socket.recv.return_value = '{"type":"error"}'
        with (
            patch("gpt_live_trial.agent.connect", new=AsyncMock(return_value=socket)),
            self.assertRaises(RuntimeError),
        ):
            await live_voice.enable("test-only")
        self.assertFalse(self.key.exists())
        self.assertEqual(live_voice.provider(), "local")
        socket.close.assert_awaited_once()

    async def test_old_page_cannot_start_paid_call(self):
        import server

        socket = AsyncMock()
        socket.headers = {"host": "localhost", "origin": "http://localhost"}
        socket.query_params = {}
        with patch.object(server, "provider", return_value="gpt-live"):
            await server.live_call(socket, "two")
        self.assertEqual(socket.close.await_args.kwargs["code"], 1008)

    async def test_dependent_suffixes_never_reach_independent_socket_decoder(self):
        import server

        socket = AsyncMock()
        socket.headers = {"host": "localhost", "origin": "http://localhost"}
        self.assertIn("paired7", server.config()["promptOnly"])
        with patch.object(server, "provider") as provider:
            await server.live_call(socket, "paired7", h264=True)
            provider.assert_not_called()
        socket.accept.assert_not_called()
        socket.close.assert_awaited_once_with(code=1008)
