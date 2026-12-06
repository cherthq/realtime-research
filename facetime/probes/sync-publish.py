"""Private-room timing fixture; uses no model or speech-provider requests."""

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
from livekit import api, rtc
from realtime.media_clock import AudioClock
from realtime.playback import PlaybackLedger, TaggedVideoSource, tag
from realtime.paired_handoff import PairWriter


async def main():
    names = json.loads(os.environ["PROBE_ROOMS"])
    out = Path(os.environ["PROBE_OUT"])
    duration = int(os.environ.get("PROBE_SECONDS", "120"))
    room = rtc.Room()
    epoch = 1
    interrupt = os.environ.get("PROBE_INTERRUPT") == "1"
    audio = rtc.AudioSource(48000, 1, queue_size_ms=100)
    video = TaggedVideoSource(512, 384, PlaybackLedger(), lambda: epoch)
    clock = AudioClock(audio, video, lambda: epoch)
    paired = None
    trace, captures = [], []
    video.on_capture = lambda f, e, v: captures.append(
        [time.monotonic(), f.playback_position[1]]
    )
    token = api.AccessToken(
        os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"]
    )
    token.with_identity("sync-source").with_grants(
        api.VideoGrants(
            room_join=True, room=names[0], can_publish=True, can_subscribe=False
        )
    )
    try:
        if os.environ.get("PROBE_PAIRED") == "1":
            port = json.loads(out.with_suffix(".handoff.json").read_text())["port"]
            paired = await PairWriter.connect(port, os.environ["PROBE_PAIR_TOKEN"])
        await room.connect(os.environ["LIVEKIT_URL"], token.to_jwt())
        for track, source in [
            (
                rtc.LocalAudioTrack.create_audio_track("audio", audio),
                rtc.TrackSource.SOURCE_MICROPHONE,
            ),
            (
                rtc.LocalVideoTrack.create_video_track("video", video),
                rtc.TrackSource.SOURCE_CAMERA,
            ),
        ]:
            await room.local_participant.publish_track(
                track,
                rtc.TrackPublishOptions(
                    source=source,
                    stream="avatar",
                    simulcast=False,
                    frame_metadata_features=[rtc.FrameMetadataFeature.FMF_FRAME_ID],
                    video_encoding=rtc.VideoEncoding(
                        max_framerate=24, max_bitrate=1600000
                    ),
                ),
            )
        await asyncio.sleep(1)
        for index in range(duration * 25):
            if os.environ.get("PROBE_STALLS") == "1" and index in (150, 300, 450):
                # The same producer interruption reaches both paths. Preserve
                # every sample; this is not a packet-loss or handset simulation.
                await asyncio.sleep({150: 0.1, 300: 0.25, 450: 0.5}[index])
            if interrupt and index == 328:
                await room.local_participant.publish_data(
                    json.dumps({"type": "cancel", "epoch": epoch}),
                    reliable=True,
                    topic="chert-control",
                )
                epoch += 1
                await clock.clear_queue()
                if paired:
                    await paired.cancel(epoch - 1)
            # Unique tone and visible binary ID prevent a missing marker from
            # shifting every subsequent match. All timings are native 25 Hz.
            elapsed = index - 100
            ident = elapsed // 75 + 1 if elapsed >= 0 and elapsed % 75 < 8 else 0
            if interrupt and 328 <= index < 333:
                ident = 0
            pixels = np.zeros((384, 512, 3), np.uint8)
            pcm = np.zeros(1920, np.int16)
            if ident:
                pixels[:] = 255
                for bit in range(8):
                    pixels[12:36, 12 + bit * 28 : 36 + bit * 28] = (
                        255 if ident & (1 << bit) else 0
                    )
                pcm = (
                    5000
                    * np.sin(
                        2
                        * np.pi
                        * (400 + ident * 100)
                        * np.arange(index * 1920, (index + 1) * 1920)
                        / 48000
                    )
                ).astype(np.int16)
            frame = rtc.VideoFrame(
                512, 384, rtc.VideoBufferType.RGB24, pixels.tobytes()
            )
            before = time.monotonic()
            speaking = bool(ident) if interrupt else True
            jobs = [clock.push_pair(tag(frame, epoch, index * 1920, speaking), pcm)]
            if paired:
                jobs.append(
                    paired.pair(pixels.tobytes(), pcm, epoch, index * 1920, speaking)
                )
            await asyncio.gather(*jobs)
            trace.append(
                [
                    index,
                    before,
                    time.monotonic(),
                    audio.queued_duration,
                    clock.queue.qsize(),
                ]
            )
        await asyncio.wait_for(clock.queue.join(), 3)
        await audio.wait_for_playout()
        await asyncio.sleep(1)
    finally:
        out.with_suffix(".source.json").write_text(
            json.dumps(dict(trace=trace, captures=captures))
        )
        await clock.aclose()
        await room.disconnect()
        await audio.aclose()
        await video.aclose()
        out.with_suffix(".done").touch()
        if paired:
            await paired.close()


asyncio.run(main())
