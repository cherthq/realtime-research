import {
  AudioFrame,
  AudioSource,
  AudioStream,
  LocalAudioTrack,
  LocalVideoTrack,
  RoomEvent,
  TrackKind,
  TrackSource,
  VideoSource,
  VideoStream,
} from '@livekit/rtc-node';
import { videoProfile as publicationProfile } from './video-profile.mjs';
import { VideoPlayout, videoDelay } from './video-playout.mjs';
import { AudioRelay } from './audio-relay.mjs';
import { PlaybackCut } from './playback-cut.mjs';
import { TaggedVideoStream, TaggedVideoSource, timingFeatures } from './tagged-video-stream.mjs';

// Publish only the selected participant's tracks. A warm job and another room
// never share streams. Removing a camera also unpublishes its far-end track.
export function forwardTracks(
  from,
  to,
  identity,
  {
    video,
    onError,
    onDiagnostics,
    audioStartupTrim = false,
    playbackControl = false,
    forwardTiming = false,
    getControl,
    videoProfile = 'standard',
    videoDelayMs = 0,
  },
) {
  const videoOptions = publicationProfile(videoProfile);
  const delay = videoDelay(videoDelayMs);
  const tracks = new Map();
  let closed = false;
  const cut = playbackControl
    ? new PlaybackCut({
        requireVideo: video,
        clearAudio: () => {
          for (const state of tracks.values()) {
            if (state.audioRelay) state.audioRelay.clear(() => state.source.clearQueue());
          }
        },
        clearVideo: () => {
          for (const state of tracks.values()) state.playout?.clear();
        },
      })
    : undefined;
  const control = (payload, participant, _kind, topic) => {
    if (
      closed ||
      participant?.identity !== identity ||
      topic !== 'chert-control' ||
      payload.length > 1024
    )
      return;
    try {
      const event = JSON.parse(new TextDecoder().decode(payload));
      if (event.type === 'cancel' && cut.cancel(event.epoch)) {
        onDiagnostics?.({ kind: 'cancel', epoch: event.epoch, ...cut.metrics });
      }
      if (
        event.type === 'cancel' &&
        Number.isInteger(event.epoch) &&
        event.epoch >= 0 &&
        event.epoch < 65535
      ) {
        void from.localParticipant
          .publishData(
            new TextEncoder().encode(JSON.stringify({ type: 'cancel_ack', epoch: event.epoch })),
            {
              reliable: true,
              destinationIdentities: [identity],
              topic: 'chert-control',
            },
          )
          .catch(() => {});
      }
    } catch {
      /* Ignore malformed/untrusted room data. */
    }
  };
  if (cut) from.on(RoomEvent.DataReceived, control);
  let polling = false;
  const controlTimer =
    cut && getControl
      ? setInterval(async () => {
          if (closed || polling) return;
          polling = true;
          try {
            const state = await getControl();
            if (!closed && !state.ended && state.cancel_epoch > 0) cut.cancel(state.cancel_epoch);
          } catch {
            /* Room notices/retries still work during a status outage. */
          } finally {
            polling = false;
          }
        }, 1000)
      : undefined;
  async function pump(track, state) {
    const audio = track.kind === TrackKind.KIND_AUDIO;
    const stream = audio
      ? new AudioStream(track, { sampleRate: 48000, numChannels: 1, frameSizeMs: 20 })
      : cut
        ? new TaggedVideoStream(track)
        : new VideoStream(track);
    const reader = stream.getReader();
    state.reader = reader;
    let source, local, publication, publishing, playout, audioRelay;
    const fail = () => {
      if (closed || state.stopped) return;
      state.stopped = true;
      audioRelay?.close();
      void reader.cancel().catch(() => {});
      onError();
    };
    try {
      while (!state.stopped) {
        const { value, done } = await reader.read();
        if (done || state.stopped) break;
        if (!source) {
          source = audio
            ? new AudioSource(48000, 1, 80)
            : cut && forwardTiming
              ? new TaggedVideoSource(value.frame.width, value.frame.height)
              : new VideoSource(value.frame.width, value.frame.height);
          state.source = source;
          local = audio
            ? LocalAudioTrack.createAudioTrack('call-audio', source)
            : LocalVideoTrack.createVideoTrack('call-video', source);
          const publicationStarted = performance.now();
          if (audio && audioStartupTrim) {
            audioRelay = new AudioRelay((value) => source.captureFrame(value), fail);
            state.audioRelay = audioRelay;
          }
          publishing = to.localParticipant
            .publishTrack(local, {
              source: audio ? TrackSource.SOURCE_MICROPHONE : TrackSource.SOURCE_CAMERA,
              simulcast: false,
              stream: 'facetime',
              ...(!audio ? videoOptions : {}),
              ...(!audio && cut && forwardTiming ? { frameMetadataFeatures: timingFeatures } : {}),
            })
            .then((pub) => {
              publication = pub;
              state.publicationMs = performance.now() - publicationStarted;
              audioRelay?.published();
            })
            .catch(fail);
          // Audio's receiver keeps draining during publication. The existing
          // caller path retains all samples; only opted-in avatar startup can
          // remove near-zero startup silence before content has been received.
          if (!audioRelay) await publishing;
          if (!audio) {
            playout = new VideoPlayout(
              (value) =>
                cut && forwardTiming
                  ? source.captureTaggedFrame(value)
                  : source.captureFrame(value.frame, undefined, value.rotation),
              delay,
              () => {
                if (!closed && !state.stopped) onError();
              },
            );
            state.playout = playout;
          }
        }
        if (state.stopped) break;
        if (audioRelay) {
          const allowed = !cut || cut.audio(value);
          audioRelay.push(
            allowed
              ? value
              : new AudioFrame(
                  new Int16Array(value.data.length),
                  value.sampleRate,
                  value.channels,
                  value.samplesPerChannel,
                ),
          );
        } else if (audio) await source.captureFrame(value);
        else if (!cut || cut.video(value.frameId)) playout.push(value);
      }
    } finally {
      playout?.close();
      audioRelay?.close();
      await reader.cancel().catch(() => {});
      reader.releaseLock();
      await publishing;
      await audioRelay?.drained();
      if (onDiagnostics && audio)
        onDiagnostics({
          kind: 'audio',
          publicationMs: state.publicationMs ?? null,
          ...(audioRelay?.metrics ?? {}),
          ...(cut ? { playback: cut.metrics } : {}),
        });
      if (publication?.sid)
        await to.localParticipant?.unpublishTrack(publication.sid, false).catch(() => {});
      await local?.close(false).catch(() => {});
      await source?.close().catch(() => {});
    }
  }
  function subscribe(track, publication, participant) {
    if (
      closed ||
      participant.identity !== identity ||
      tracks.has(publication.sid) ||
      publication.muted
    )
      return;
    if (track.kind !== TrackKind.KIND_AUDIO && !(video && track.kind === TrackKind.KIND_VIDEO))
      return;
    const state = { stopped: false };
    tracks.set(publication.sid, state);
    state.task = pump(track, state)
      .catch(() => {
        if (!closed && !state.stopped) onError();
      })
      .finally(() => {
        if (tracks.get(publication.sid) === state) tracks.delete(publication.sid);
      });
  }
  function stop(publication, participant) {
    if (participant.identity !== identity) return;
    const state = tracks.get(publication.sid);
    if (!state) return;
    state.stopped = true;
    state.playout?.close();
    state.audioRelay?.close();
    void state.reader?.cancel().catch(() => {});
    return state.task;
  }
  const muted = (pub, p) => {
    void stop(pub, p);
  };
  const unsubscribed = (_track, pub, p) => {
    void stop(pub, p);
  };
  const unmuted = async (pub, p) => {
    const previous = tracks.get(pub.sid);
    if (previous?.stopped) await previous.task;
    if (pub.track && !pub.muted) subscribe(pub.track, pub, p);
  };
  from
    .on(RoomEvent.TrackSubscribed, subscribe)
    .on(RoomEvent.TrackUnsubscribed, unsubscribed)
    .on(RoomEvent.TrackMuted, muted)
    .on(RoomEvent.TrackUnmuted, unmuted);
  const p = from.remoteParticipants.get(identity);
  for (const pub of p?.trackPublications.values() ?? [])
    if (pub.track) subscribe(pub.track, pub, p);
  return async () => {
    closed = true;
    clearInterval(controlTimer);
    if (cut) from.off(RoomEvent.DataReceived, control);
    from
      .off(RoomEvent.TrackSubscribed, subscribe)
      .off(RoomEvent.TrackUnsubscribed, unsubscribed)
      .off(RoomEvent.TrackMuted, muted)
      .off(RoomEvent.TrackUnmuted, unmuted);
    await Promise.allSettled(
      [...tracks.values()].map(async (state) => {
        state.stopped = true;
        state.playout?.close();
        state.audioRelay?.close();
        await state.reader?.cancel().catch(() => {});
        await state.task;
      }),
    );
  };
}
