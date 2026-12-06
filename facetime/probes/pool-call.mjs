// Private caller-room probe. It measures decoded reception, never handset playout.
// The controller owns this test room; the avatar must not delete it on teardown.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { readFile, writeFile, access } from 'node:fs/promises';
import { join } from 'node:path';
import { randomUUID, randomBytes } from 'node:crypto';
const app = process.env.PROBE_APP,
  out = process.env.PROBE_OUT;
if (!app || !out) throw Error('PROBE_APP and PROBE_OUT are required');
const require = createRequire(join(app, 'package.json'));
const rtc = await import(pathToFileURL(require.resolve('@livekit/rtc-node')).href);
const {
  Room,
  RoomEvent,
  VideoStream,
  AudioStream,
  TrackKind,
  AudioSource,
  AudioFrame,
  LocalAudioTrack,
  TrackSource,
  dispose,
} = rtc;
const { AccessToken, RoomServiceClient } = await import(
  pathToFileURL(require.resolve('livekit-server-sdk')).href
);
const { startSession } = await import(pathToFileURL(join(app, 'session.mjs')).href);
const { forwardTracks } = await import(pathToFileURL(join(app, 'media.mjs')).href);
const { waitingRoom } = await import(pathToFileURL(join(app, 'waiting-room.mjs')).href);
const { TaggedVideoStream } = await import(
  pathToFileURL(join(app, 'tagged-video-stream.mjs')).href
);
const pairedMode = process.env.PROBE_PAIRED === '1';
const direct = pairedMode || process.env.PROBE_DIRECT === '1',
  duration = Number(process.env.PROBE_SECONDS || 45);
const audioName = pairedMode ? 'paired-audio' : direct ? 'avatar-audio' : 'call-audio';
const videoName = pairedMode ? 'paired-video' : direct ? 'avatar-video' : 'call-video';
if (!(duration >= 15 && duration <= 300)) throw Error('Duration must be 15–300 seconds');
const url = process.env.LIVEKIT_URL,
  origin = process.env.CHERT_AVATAR_ORIGIN || 'http://127.0.0.1:18837';
const service = new RoomServiceClient(
  url.replace(/^ws/, 'http'),
  process.env.LIVEKIT_API_KEY,
  process.env.LIVEKIT_API_SECRET,
);
const name = 'bridge-v2-' + randomUUID(),
  callerId = 'chert-bridge-probe-' + randomUUID(),
  controlId = 'agent-probe-' + randomUUID();
const caller = new Room(),
  control = new Room(),
  inner = new Room(),
  abort = new AbortController();
const readers = [],
  tasks = [],
  closes = [],
  tracks = {},
  errors = [],
  receivedAudio = [];
const result = {
  scope: 'Private LiveKit caller receiver, not FaceTime phone playback',
  direct,
  tracks,
  errors,
  events: [],
};
let active,
  session,
  waiting,
  source,
  local,
  pump,
  paired,
  stopping = false,
  created = false,
  stopPump = false,
  inputAt;
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}
async function save() {
  await writeFile(out + '.json', JSON.stringify(result, null, 2), { mode: 0o600 });
}
async function api(path, method = 'GET', body, headers = {}) {
  const r = await fetch(origin + path, {
    method,
    headers: { 'content-type': 'application/json', ...headers },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(15000),
  });
  if (!r.ok) throw Error('API ' + r.status);
  return r.status === 204 ? {} : r.json();
}
async function joinRoom(room, identity, subscribe) {
  const token = new AccessToken(process.env.LIVEKIT_API_KEY, process.env.LIVEKIT_API_SECRET, {
    identity,
    ttl: 600,
  });
  token.addGrant({ room: name, roomJoin: true, canPublish: true, canSubscribe: true });
  await room.connect(url, await token.toJwt(), { autoSubscribe: subscribe, dynacast: false });
}
caller.on(RoomEvent.TrackSubscribed, (track, pub, participant) => {
  if (participant.identity === callerId) return;
  const video = track.kind === TrackKind.KIND_VIDEO;
  const row = (tracks[pub.name] ??= {
    frames: 0,
    sound: 0,
    sizes: {},
    times: [],
    sound_times: [],
    frame_ids: [],
  });
  const reader = (
    video
      ? new TaggedVideoStream(track)
      : new AudioStream(track, { sampleRate: 48000, numChannels: 1, frameSizeMs: 20 })
  ).getReader();
  readers.push(reader);
  tasks.push(
    (async () => {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const now = performance.now();
        row.frames++;
        row.times.push(now);
        if (video) {
          const size = value.frame.width + 'x' + value.frame.height;
          row.sizes[size] = (row.sizes[size] || 0) + 1;
          row.frame_ids.push(value.frameId ?? null);
        } else {
          if (pub.name !== 'queue-audio')
            receivedAudio.push(
              Buffer.from(
                new Uint8Array(value.data.buffer, value.data.byteOffset, value.data.byteLength),
              ),
            );
          let energy = 0;
          for (const x of value.data) energy += x * x;
          if (Math.sqrt(energy / value.data.length) > 48) {
            row.sound++;
            row.sound_times.push(now);
          }
        }
      }
    })().catch((e) => {
      if (!stopping) errors.push(e.name);
    }),
  );
});
const observedFetch = async (...args) => {
  const r = await fetch(...args);
  if (r.status === 201 && String(args[0]).includes('/api/')) {
    const body = await r.clone().json();
    if (body.id && body.session_key) session = body;
  }
  if (!r.ok && String(args[0]).includes('/api/')) {
    const body = await r
      .clone()
      .json()
      .catch(() => ({}));
    result.failed_response = { status: r.status, detail: body.detail };
  }
  return r;
};
try {
  await service.createRoom({
    name,
    emptyTimeout: 60,
    metadata: JSON.stringify({ chert_bridge_ready: true }),
  });
  created = true;
  await joinRoom(control, controlId, !direct);
  await joinRoom(caller, callerId, true);
  result.connected_at = performance.now();
  await save();
  let handoff;
  if (pairedMode) {
    const { pairedRoom } = await import(pathToFileURL(join(app, 'paired-room.mjs')).href);
    const token = randomBytes(32).toString('hex');
    paired = await pairedRoom(control, {
      token,
      deferPublication: true,
      onError: () => abort.abort(),
      onDiagnostics: (metrics) => {
        result.pair_metrics = metrics;
      },
    });
    handoff = { port: paired.port, token };
  }
  active = await startSession(origin, observedFetch, {
    configToken: process.env.CHERT_AVATAR_CONFIG_TOKEN,
    signal: abort.signal,
    directRoom: direct
      ? {
          room: name,
          caller: callerId,
          control: controlId,
          video: true,
          ...(handoff ? { paired: handoff } : {}),
        }
      : undefined,
    onQueued: async (place) => {
      result.events.push({ type: 'queued', position: place.position, at: performance.now() });
      waiting ??= await waitingRoom(control, { onError: () => abort.abort() });
      await waiting.update(place.position);
      await save();
    },
    onReady: async () => {
      await waiting?.close();
      waiting = undefined;
      result.events.push({ type: 'waiting_closed', at: performance.now() });
    },
  });
  if (!session) throw Error('Missing private start receipt');
  await waiting?.close();
  waiting = undefined;
  result.started_at = performance.now();
  result.id = session.id;
  if (!direct) {
    await inner.connect(active.connection.url, active.connection.token, {
      autoSubscribe: true,
      dynacast: false,
    });
    closes.push(
      forwardTracks(inner, control, 'avatar', {
        video: true,
        onError: () => abort.abort(),
        audioStartupTrim: true,
        playbackControl: true,
        videoDelayMs: 200,
        videoProfile: 'standard',
      }),
    );
    closes.push(
      forwardTracks(control, inner, callerId, { video: true, onError: () => abort.abort() }),
    );
  }
  await writeFile(out + '.ready', 'ready', { mode: 0o600 });
  // Fixed input starts only after media subscriptions have settled. No greeting
  // is requested, so the answer onset cannot be mistaken for a greeting.
  await pause(3000);
  const fixture = process.env.PROBE_PCM ? await readFile(process.env.PROBE_PCM) : undefined;
  const input = fixture
    ? new Int16Array(
        fixture.buffer.slice(fixture.byteOffset, fixture.byteOffset + fixture.byteLength),
      )
    : undefined;
  const endSample = Number(process.env.PROBE_INPUT_SAMPLES || input?.length || 0);
  source = new AudioSource(48000, 1, 80);
  local = LocalAudioTrack.createAudioTrack('fixed-caller', source);
  await caller.localParticipant.publishTrack(local, { source: TrackSource.SOURCE_MICROPHONE });
  inputAt = performance.now();
  result.input_at = inputAt;
  result.input_end_at = inputAt + endSample / 48;
  pump = (async () => {
    for (let i = 0; !stopPump; i += 960) {
      await pause(Math.max(0, inputAt + i / 48 - performance.now()));
      const data = new Int16Array(960);
      if (input && i < endSample) data.set(input.subarray(i, Math.min(i + 960, endSample)));
      if (!stopPump) await source.captureFrame(new AudioFrame(data, 48000, 1, 960));
    }
  })().catch((e) => {
    if (!stopping) errors.push(e.name);
  });
  if (!input) await active.greet();
  const until = performance.now() + duration * 1000;
  while (performance.now() < until && !(await exists(out + '.stop'))) {
    abort.signal.throwIfAborted();
    const heard = tracks[audioName];
    if (process.env.PROBE_INTERRUPT === '1' && !result.interrupt && heard?.sound >= 30) {
      result.interrupt = {
        requested_at: performance.now(),
        scope: 'HTTP cancellation to private decoded receiver; not caller VAD or handset',
      };
      const cut = await api('/api/sessions/' + session.id + '/interrupt', 'POST', undefined, {
        'x-session-key': session.session_key,
      });
      result.interrupt.ack_at = performance.now();
      result.interrupt.epoch = cut.metrics?.epoch;
    }
    await pause(20);
  }
  result.session = await api('/api/sessions/' + session.id, 'GET', undefined, {
    'x-session-key': session.session_key,
  });
  result.transcripts = await api('/api/sessions/' + session.id + '/transcripts', 'GET', undefined, {
    'x-session-key': session.session_key,
  });
  // Never write the session's bearer key or connection token into probe results.
  delete result.session.session_key;
  delete result.session.connection;
  result.passed = errors.length === 0;
} catch (e) {
  result.passed = false;
  result.failure = e.message;
} finally {
  stopping = true;
  stopPump = true;
  abort.abort();
  await pump;
  await Promise.allSettled(readers.map((r) => r.cancel()));
  await Promise.allSettled(tasks);
  await waiting?.close();
  await Promise.allSettled(closes.map((f) => f()));
  await local?.close().catch(() => {});
  await source?.close().catch(() => {});
  await inner.disconnect().catch(() => {});
  if (active)
    await active.close().catch((e) => {
      result.cleanup_error = e.message;
      result.passed = false;
    });
  await paired?.close();
  if (created) {
    try {
      const participants = await service.listParticipants(name);
      result.room_survived_worker_cleanup =
        participants.some((p) => p.identity === callerId) &&
        participants.some((p) => p.identity === controlId);
    } catch {
      result.room_survived_worker_cleanup = false;
    }
  }
  await caller.disconnect().catch(() => {});
  await control.disconnect().catch(() => {});
  if (created) await service.deleteRoom(name).catch(() => {});
  for (const row of Object.values(tracks)) {
    if (row.times.length > 1) {
      row.received_fps = ((row.times.length - 1) * 1000) / (row.times.at(-1) - row.times[0]);
      row.max_gap_ms = Math.max(...row.times.slice(1).map((t, i) => t - row.times[i]));
    }
    if (inputAt && row.sound_times.length)
      row.first_sound_after_input_end_ms =
        row.sound_times.find((t) => t >= result.input_end_at) - result.input_end_at;
  }
  if (result.interrupt) {
    const cut = result.interrupt,
      spoken = tracks[audioName];
    const after = spoken?.sound_times.filter((t) => t >= cut.requested_at) || [];
    cut.last_voiced_tail_ms = after.length ? after.at(-1) - cut.requested_at : 0;
    const visual = tracks[videoName];
    cut.metadata_frames = visual?.frame_ids.filter(Number.isInteger).length || 0;
    if (cut.metadata_frames) {
      const stale = visual.times.filter(
        (t, i) =>
          t >= cut.requested_at &&
          Number.isInteger(visual.frame_ids[i]) &&
          visual.frame_ids[i] % 65536 > 0 &&
          Math.floor(visual.frame_ids[i] / 65536) - 1 < cut.epoch,
      );
      cut.last_old_speaking_frame_ms = stale.length ? stale.at(-1) - cut.requested_at : 0;
    }
  }
  if (receivedAudio.length)
    await writeFile(out + '.received.s16le', Buffer.concat(receivedAudio), { mode: 0o600 });
  const visual = tracks[videoName];
  const spoken = tracks[audioName];
  result.media_checks = {
    video_512_384: (visual?.sizes['512x384'] || 0) >= 200,
    audible_reply: (spoken?.sound || 0) >= (result.interrupt ? 30 : 50),
    room_owned_by_controller: result.room_survived_worker_cleanup === true,
  };
  if (Object.values(result.media_checks).some((v) => !v)) result.passed = false;
  await save();
  await dispose();
}
if (!result.passed) process.exitCode = 1;
