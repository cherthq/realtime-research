import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

from livekit import rtc
import pytest

from realtime.worker import DemoWorker
from realtime.config import Settings


@pytest.mark.parametrize(
    "video,bitrate", [(True, 1600000), (True, 260000), (False, 260000)]
)
def test_real_media_publication_and_camera_contract(monkeypatch, video, bitrate):
    async def run():
        handlers = {}

        def on(event):
            def register(fn):
                handlers[event] = fn
                return fn

            return register

        room = NS(
            on=on,
            connect=AsyncMock(),
            remote_participants={},
            local_participant=NS(publish_track=AsyncMock()),
        )
        camera = NS(track_sid=None, attach=Mock(), clear=Mock())
        worker = NS(
            room=room,
            settings=Settings(),
            room_name="test-room",
            caller_identity="browser",
            publisher_identity="avatar",
            publisher_is_agent=False,
            audio=object(),
            video=object(),
            publish_video=video,
            caller_video_enabled=video,
            video_max_bitrate=bitrate,
            camera=camera,
            voice=object(),
            mic_tasks=set(),
            _microphone=AsyncMock(),
            _mic_done=lambda t: None,
            startup=NS(mark=Mock()),
        )
        monkeypatch.setattr(
            rtc.LocalVideoTrack, "create_video_track", lambda *_: "video"
        )
        monkeypatch.setattr(
            rtc.LocalAudioTrack, "create_audio_track", lambda *_: "audio"
        )
        await DemoWorker._connect_media(worker)
        calls = room.local_participant.publish_track.await_args_list
        assert [c.args[0] for c in calls] == (
            ["video", "audio"] if video else ["audio"]
        )
        if video:
            opts = calls[0].args[1]
            assert not opts.simulcast and opts.video_encoding.max_bitrate == bitrate
            assert opts.video_encoding.max_framerate == 24
        track = NS(kind=rtc.TrackKind.KIND_VIDEO)
        pub = NS(source=rtc.TrackSource.SOURCE_CAMERA, sid="camera-1", track=track)
        handlers["track_subscribed"](track, pub, NS(identity="untrusted-other"))
        camera.attach.assert_not_called()
        handlers["track_subscribed"](track, pub, NS(identity="browser"))
        assert camera.attach.call_count == int(video)
        camera.track_sid = pub.sid
        handlers["track_muted"](pub, NS(identity="browser"))
        camera.clear.assert_called_once()
        handlers["track_unmuted"](pub, NS(identity="browser"))
        assert camera.attach.call_count == 2 * int(video)
        audio = NS(kind=rtc.TrackKind.KIND_AUDIO)
        handlers["track_subscribed"](audio, NS(), NS(identity="browser"))
        await asyncio.gather(*worker.mic_tasks)
        worker._microphone.assert_awaited_once_with(audio)

    asyncio.run(run())
