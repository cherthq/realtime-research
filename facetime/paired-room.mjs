import {
  AudioFrame,
  AudioSource,
  LocalAudioTrack,
  LocalVideoTrack,
  TrackSource,
  VideoFrame,
  VideoBufferType,
} from '@livekit/rtc-node';
import { TaggedVideoSource, timingFeatures } from './tagged-video-stream.mjs';
import { PairedPublisher, listenPaired } from './paired-handoff.mjs';

export async function pairedRoom(
  room,
  { token, video = true, deferPublication = false, onError, onCancel, onDiagnostics = () => {} },
) {
  const audio = new AudioSource(48000, 1, 100);
  const source = new TaggedVideoSource(512, 384);
  const tracks = [],
    publications = [];
  const publisher = new PairedPublisher({
    video,
    captureAudio: (pcm) => audio.captureFrame(new AudioFrame(pcm, 48000, 1, 1920)),
    // rtc-node 0.13.35 reports milliseconds; Python's equivalent uses seconds.
    queuedSeconds: () => audio.queuedDuration / 1000,
    clearAudio: () => audio.clearQueue(),
    captureVideo: (rgb, h) =>
      source.captureTaggedFrame({
        frame: new VideoFrame(new Uint8Array(rgb), 512, 384, VideoBufferType.RGB24),
        frameId: (h.epoch + 1) * 65536 + (h.speaking ? h.position / 1920 + 1 : 0),
      }),
  });
  let listener, publicationTask, closing;
  const close = () =>
    (closing ||= (async () => {
      if (listener) await listener.close();
      else publisher.close();
      await publicationTask?.catch(() => {});
      onDiagnostics({ ...publisher.metrics, scope: 'paired_source_not_phone_playback' });
      for (const p of publications)
        await room.localParticipant.unpublishTrack(p.sid, false).catch(() => {});
      for (const t of tracks) await t.close(false).catch(() => {});
      await audio.close();
      await source.close();
    })());
  async function publish() {
    tracks.push(LocalAudioTrack.createAudioTrack('paired-audio', audio));
    if (video) tracks.push(LocalVideoTrack.createVideoTrack('paired-video', source));
    for (let i = 0; i < tracks.length; i++) {
      if (closing) throw Error('Paired publisher closed during startup');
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
  }
  try {
    if (!deferPublication) await (publicationTask = publish());
    listener = await listenPaired({
      token,
      publisher,
      onError,
      onCancel,
      onAuthenticate: () => (publicationTask ||= publish()),
    });
    return { port: listener.port, close, metrics: publisher.metrics };
  } catch (error) {
    await close();
    throw error;
  }
}
