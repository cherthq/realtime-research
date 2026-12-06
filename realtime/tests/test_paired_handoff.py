import asyncio
import json
import struct
from types import SimpleNamespace

import numpy as np

from realtime.paired_handoff import PairWriter, PairedClock, HandoffAudio, encode_packet


def test_pair_and_cancel_share_one_authenticated_call_and_cancellation_does_not_wait_for_pair_ack():
    async def run():
        messages = []

        async def serve(reader, writer):
            pending = None
            try:
                while True:
                    (size,) = struct.unpack("!I", await reader.readexactly(4))
                    packet = await reader.readexactly(size)
                    (length,) = struct.unpack("!I", packet[:4])
                    h = json.loads(packet[4 : 4 + length])
                    body = packet[4 + length :]
                    messages.append((h, body))
                    if h["type"] == "hello":
                        assert h["token"] == "a" * 64
                        writer.write(encode_packet(dict(v=1, type="ready")))
                    elif h["type"] == "pair":
                        pending = h["seq"]
                    else:
                        writer.write(
                            encode_packet(
                                dict(v=1, type="cancel_ack", epoch=h["epoch"])
                            )
                        )
                        writer.write(
                            encode_packet(
                                dict(
                                    v=1,
                                    type="ack",
                                    seq=pending,
                                    accepted=False,
                                    video=False,
                                )
                            )
                        )
                    await writer.drain()
            except asyncio.IncompleteReadError:
                pass
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        async with server:
            p = await PairWriter.connect(server.sockets[0].getsockname()[1], "a" * 64)
            task = asyncio.create_task(
                p.pair(bytes(512 * 384 * 3), np.full(1920, 173, np.int16), 1, 0, True)
            )
            while len(messages) < 2:
                await asyncio.sleep(0)
            ack = await p.cancel(2)
            assert ack["epoch"] == 2
            assert not (await task)["accepted"]
            assert np.frombuffer(messages[1][1][:3840], "<i2").tolist() == [173] * 1920
            await p.close()
        assert [h["type"] for h, _ in messages] == ["hello", "pair", "cancel"]

    asyncio.run(run())


def test_clock_uses_acknowledged_publication_for_context_and_never_reports_rejected_frames():
    async def run():
        receipts = []
        calls = []

        class Writer:
            closed = False
            accept = True

            async def pair(self, rgb, pcm, epoch, position, valid):
                calls.append((epoch, position, valid))
                return dict(accepted=self.accept, video=self.accept, queue_ms=20)

            async def cancel(self, epoch):
                receipts.append(("cancel", epoch))

            async def close(self):
                self.closed = True

        from realtime.playback import PlaybackLedger

        writer = Writer()
        current = [1]
        transformed = []

        def transform(frame):
            transformed.append(frame.playback_audible)
            return frame

        video = SimpleNamespace(
            frame_transform=transform,
            ledger=PlaybackLedger(),
            rate_inputs=0,
            rate_outputs=0,
            rate_limited_frames=0,
            on_capture=lambda f, e, v: receipts.append((e, v)),
        )
        clock = PairedClock(writer, HandoffAudio(), video, lambda: current[0])
        frame = SimpleNamespace(
            data=bytes(512 * 384 * 3), playback_position=(1, 0, True)
        )
        pcm = np.ones(1920, np.int16)
        await clock.push_pair(frame, pcm)
        assert receipts == [(1, True)]
        assert transformed == [False]  # Quiet speech padding must not signal onset.
        writer.accept = False
        await clock.push_pair(frame, pcm)
        assert len(receipts) == 1
        current[0] = 2
        await clock.push_pair(frame, pcm)
        assert len(calls) == 2
        await clock.mute_audio()
        assert receipts[-1] == ("cancel", 2)
        await clock.aclose()

    asyncio.run(run())
