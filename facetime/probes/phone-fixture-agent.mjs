// Separate, explicitly selected standard-CLI agent; never the normal demo entry.
import { fileURLToPath } from 'node:url';
import { AutoSubscribe, cli, defineAgent, ServerOptions } from '@livekit/agents';
import {
  AudioFrame,
  AudioSource,
  LocalAudioTrack,
  LocalVideoTrack,
  RoomEvent,
  TrackSource,
  VideoFrame,
  VideoBufferType,
} from '@livekit/rtc-node';
import { TaggedVideoSource, timingFeatures } from '../tagged-video-stream.mjs';
import { PairedPublisher } from '../paired-handoff.mjs';
import { greetOnBridgeReady as whenBridgeReady } from '../greet.mjs';
import { playMarkerFixture } from './phone-marker-fixture.mjs';

if (process.env.CHERT_PHONE_FIXTURE !== '1')
  throw Error('Explicit CHERT_PHONE_FIXTURE=1 is required');
const agentName = 'chert-avatar-sync-check';

export default defineAgent({
  entry: async (ctx) => {
    const room = ctx.room,
      abort = new AbortController();
    let setup,
      task,
      readyListener,
      timer,
      audio,
      video,
      publisher,
      closed = false;
    const tracks = [],
      publications = [];
    const stop = () => {
      if (closed) return;
      closed = true;
      abort.abort();
      readyListener?.();
      clearTimeout(timer);
      publisher?.close();
      ctx.shutdown('Bounded phone diagnostic ended');
    };
    async function join(participant) {
      if (!participant.identity.startsWith('chert-bridge-') || setup || closed) return;
      setup = (async () => {
        audio = new AudioSource(48000, 1, 100);
        video = new TaggedVideoSource(512, 384);
        publisher = new PairedPublisher({
          captureAudio: (pcm) => audio.captureFrame(new AudioFrame(pcm, 48000, 1, 1920)),
          queuedSeconds: () => audio.queuedDuration / 1000,
          clearAudio: () => audio.clearQueue(),
          captureVideo: (rgb, h) =>
            video.captureTaggedFrame({
              frame: new VideoFrame(new Uint8Array(rgb), 512, 384, VideoBufferType.RGB24),
              frameId: 2 * 65536 + h.seq + 1,
            }),
        });
        tracks.push(
          LocalAudioTrack.createAudioTrack('sync-audio', audio),
          LocalVideoTrack.createVideoTrack('sync-video', video),
        );
        for (let i = 0; i < tracks.length; i++) {
          abort.signal.throwIfAborted();
          publications.push(
            await room.localParticipant.publishTrack(tracks[i], {
              source: i ? TrackSource.SOURCE_CAMERA : TrackSource.SOURCE_MICROPHONE,
              stream: 'facetime',
              simulcast: false,
              ...(i
                ? {
                    videoEncoding: { maxFramerate: 24, maxBitrate: 1600000 },
                    frameMetadataFeatures: timingFeatures,
                  }
                : {}),
            }),
          );
        }
        abort.signal.throwIfAborted();
        const output = {
          push: async (pair, index) => {
            const payload = Buffer.alloc(3840 + pair.rgb.length);
            for (let i = 0; i < pair.pcm.length; i++) payload.writeInt16LE(pair.pcm[i], i * 2);
            pair.rgb.copy(payload, 3840);
            await publisher.accept(
              {
                v: 1,
                type: 'pair',
                seq: index,
                epoch: 1,
                position: index * 1920,
                speaking: true,
                samples: 1920,
                width: 512,
                height: 384,
              },
              payload,
            );
          },
        };
        timer = setTimeout(stop, 30000);
        readyListener = whenBridgeReady(room, () => {
          clearTimeout(timer);
          task = playMarkerFixture(output, {
            signal: abort.signal,
            seconds: 60,
            onMarker: (mark) =>
              console.info(JSON.stringify({ event: 'phone_fixture_marker', ...mark })),
          })
            .then((result) =>
              console.info(JSON.stringify({ event: 'phone_fixture_complete', ...result })),
            )
            .catch((error) => {
              if (!abort.signal.aborted) console.error('Phone fixture failed', error.name);
            })
            .finally(stop);
        });
      })().catch((error) => {
        if (!abort.signal.aborted) console.error('Phone fixture setup failed', error.name);
        stop();
      });
    }
    room.on(RoomEvent.ParticipantConnected, join);
    room.on(RoomEvent.ParticipantDisconnected, (p) => {
      if (p.identity.startsWith('chert-bridge-')) stop();
    });
    ctx.addShutdownCallback(async () => {
      closed = true;
      abort.abort();
      readyListener?.();
      clearTimeout(timer);
      publisher?.close();
      await setup;
      await task;
      await publisher?.tail;
      for (const p of publications)
        await room.localParticipant.unpublishTrack(p.sid, false).catch(() => {});
      for (const t of tracks) await t.close(false).catch(() => {});
      await Promise.allSettled([audio?.close(), video?.close()]);
    });
    await ctx.connect(undefined, AutoSubscribe.SUBSCRIBE_NONE);
    for (const p of room.remoteParticipants.values()) await join(p);
  },
});

cli.runApp(
  new ServerOptions({
    agent: fileURLToPath(import.meta.url),
    agentName,
    numIdleProcesses: 1,
    host: '127.0.0.1',
    port: 18849,
  }),
);
