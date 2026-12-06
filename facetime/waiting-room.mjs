// CPU-only waiting media. No avatar lease or live voice session while queued.
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import {
  AudioFrame,
  AudioSource,
  LocalAudioTrack,
  LocalVideoTrack,
  TrackSource,
  VideoBufferType,
  VideoFrame,
  VideoSource,
} from '@livekit/rtc-node';
import { greetOnBridgeReady } from './greet.mjs';

export async function waitingRoom(
  room,
  { video = true, onError = () => {}, directory = process.env.CHERT_QUEUE_MEDIA_DIR } = {},
) {
  if (!directory) throw new Error('Waiting-room media is not configured');
  const data = await readFile(join(directory, 'waiting.s16le'));
  if (!data.length || data.length % 2 || data.length > 48000 * 2 * 15)
    throw new Error('Invalid waiting announcement');
  const pcm = new Int16Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
  let closed = false,
    playing = false,
    offset = 0,
    lastAnnouncement = -Infinity,
    position;
  let frame;
  const controller = new AbortController();
  const source = new AudioSource(48000, 1, 80);
  const audio = LocalAudioTrack.createAudioTrack('queue-audio', source);
  const visual = video ? new VideoSource(512, 384) : undefined;
  const track = visual ? LocalVideoTrack.createVideoTrack('queue-video', visual) : undefined;
  const publications = [];
  let pump, tick, stopReady;
  const close = async () => {
    if (closed) return;
    closed = true;
    controller.abort();
    stopReady?.();
    clearInterval(tick);
    source.clearQueue();
    await pump?.catch(() => {});
    for (const pub of publications)
      await room.localParticipant?.unpublishTrack(pub.sid, false).catch(() => {});
    await audio.close(false).catch(() => {});
    await track?.close(false).catch(() => {});
    await source.close().catch(() => {});
    await visual?.close().catch(() => {});
  };
  const update = async (n) => {
    n = Math.max(0, Math.min(100, Math.floor(Number(n) || 0)));
    if (closed || n === position || !visual) return;
    const bytes = await readFile(join(directory, `position-${n}.rgb`));
    if (bytes.length !== 512 * 384 * 3) throw new Error('Invalid waiting card');
    if (closed) return;
    position = n;
    frame = new VideoFrame(bytes, 512, 384, VideoBufferType.RGB24);
    visual.captureFrame(frame);
  };
  try {
    publications.push(
      await room.localParticipant.publishTrack(audio, {
        source: TrackSource.SOURCE_MICROPHONE,
        stream: 'facetime',
        simulcast: false,
      }),
    );
    if (track)
      publications.push(
        await room.localParticipant.publishTrack(track, {
          source: TrackSource.SOURCE_CAMERA,
          stream: 'facetime',
          simulcast: false,
          videoEncoding: { maxBitrate: 1600000n, maxFramerate: 24 },
        }),
      );
    await update(0);
    // Keep the encoder's input clock stable; sparse frames caused the RTC
    // encoder to collapse a readable waiting card to tiny adaptive layers.
    tick = setInterval(() => {
      if (frame && !closed) visual.captureFrame(frame);
    }, 1000 / 24);
    stopReady = greetOnBridgeReady(room, () => {
      playing = true;
    });
    pump = (async () => {
      let next = performance.now();
      while (!closed) {
        const samples = new Int16Array(960);
        const now = performance.now();
        if (playing && (offset > 0 || now - lastAnnouncement >= 30000)) {
          if (offset === 0) lastAnnouncement = now;
          const end = Math.min(offset + 960, pcm.length);
          samples.set(pcm.subarray(offset, end));
          offset = end === pcm.length ? 0 : end;
        }
        await source.captureFrame(new AudioFrame(samples, 48000, 1, 960));
        next = Math.max(next + 20, performance.now());
        await delay(Math.max(1, next - performance.now()), undefined, {
          signal: controller.signal,
        });
      }
    })().catch((error) => {
      if (!closed) {
        onError(error);
        void close();
      }
    });
    return { update, close };
  } catch (error) {
    await close();
    throw error;
  }
}
