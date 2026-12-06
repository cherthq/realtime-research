// Isolated rooms only. Do not pass production room names.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { writeFile, access } from 'node:fs/promises';
const app = process.env.PROBE_APP;
const require = createRequire(`${app}/package.json`);
const { AccessToken, RoomServiceClient } = await import(
  pathToFileURL(require.resolve('livekit-server-sdk')).href
);
const { Room, RoomEvent, TrackKind, AudioStream, VideoBufferType, dispose } = await import(
  pathToFileURL(require.resolve('@livekit/rtc-node')).href
);
const { forwardTracks } = await import(pathToFileURL(`${app}/media.mjs`).href);
const { TaggedVideoStream } = await import(pathToFileURL(`${app}/tagged-video-stream.mjs`).href);
const { watchTransport } = await import(
  pathToFileURL(`${process.env.PROBE_MODULES}/transport-stats.mjs`).href
);
const names = JSON.parse(process.env.PROBE_ROOMS),
  out = process.env.PROBE_OUT;
if (names.length !== 2 || names.some((n) => !/^syncprobe-[a-f0-9]+-[01]$/.test(n)))
  throw Error('Private probe rooms required');
const service = new RoomServiceClient(
  process.env.LIVEKIT_URL.replace(/^ws/, 'http'),
  process.env.LIVEKIT_API_KEY,
  process.env.LIVEKIT_API_SECRET,
);
const rooms = [],
  readers = [],
  tasks = [],
  closers = [],
  stats = [],
  diagnostics = [],
  errors = [];
const events = { direct: { a: [], v: [] }, relay: { a: [], v: [] } },
  frames = { direct: [], relay: [] };
const audioTrace = { direct: [], relay: [] };
const lifecycle = [];
const cancellations = [];
let running = true;
async function join(name, identity, publish, subscribe, handler) {
  const room = new Room();
  rooms.push(room);
  room.on(RoomEvent.DataReceived, (payload, participant, _kind, topic) => {
    if (participant?.identity !== 'sync-source' || topic !== 'chert-control') return;
    const event = JSON.parse(new TextDecoder().decode(payload));
    if (event.type === 'cancel')
      cancellations.push({ identity, epoch: event.epoch, at: performance.now() });
  });
  for (const event of [
    RoomEvent.TrackSubscribed,
    RoomEvent.TrackUnsubscribed,
    RoomEvent.Reconnecting,
    RoomEvent.Reconnected,
    RoomEvent.Disconnected,
  ]) {
    room.on(event, (...args) =>
      lifecycle.push({
        identity,
        event,
        at: performance.now(),
        ...(event === RoomEvent.TrackSubscribed
          ? { kind: args[0].kind, participant: args[2].identity }
          : {}),
      }),
    );
  }
  if (handler) room.on(RoomEvent.TrackSubscribed, handler);
  const token = new AccessToken(process.env.LIVEKIT_API_KEY, process.env.LIVEKIT_API_SECRET, {
    identity,
    ttl: 600,
  });
  token.addGrant({ room: name, roomJoin: true, canPublish: publish, canSubscribe: subscribe });
  await room.connect(process.env.LIVEKIT_URL, await token.toJwt(), {
    autoSubscribe: subscribe,
    dynacast: false,
  });
  closers.push(
    watchTransport(room, identity, (line) => stats.push(JSON.parse(line)), { intervalMs: 1000 }),
  );
  return room;
}
function observe(label, identity) {
  return (track, pub, participant) => {
    if (participant.identity !== identity) return;
    const video = track.kind === TrackKind.KIND_VIDEO;
    const reader = (
      video
        ? new TaggedVideoStream(track)
        : new AudioStream(track, { sampleRate: 48000, numChannels: 1, frameSizeMs: 20 })
    ).getReader();
    readers.push(reader);
    tasks.push(
      (async () => {
        let previous = 0,
          samples = 0,
          onset,
          toneIds = [],
          emitted = false;
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          const at = performance.now();
          let ident = 0;
          if (video) {
            const frame =
              value.frame.type === VideoBufferType.I420
                ? value.frame
                : value.frame.convert(VideoBufferType.I420);
            if (frame.data[100 * frame.width + 300] > 180) {
              for (let bit = 0; bit < 8; bit++)
                if (frame.data[24 * frame.width + 24 + bit * 28] > 180) ident |= 1 << bit;
            }
            frames[label].push({
              at,
              frameId: value.frameId ?? null,
              timestampUs: String(value.timestampUs),
            });
          } else {
            let energy = 0,
              crossings = 0;
            for (let i = 0; i < value.data.length; i++) {
              energy += value.data[i] ** 2;
              if (i && value.data[i - 1] <= 0 && value.data[i] > 0) crossings++;
            }
            const rms = Math.sqrt(energy / value.data.length);
            if (rms > 700)
              ident = Math.round(((crossings * 48000) / value.data.length - 400) / 100);
            audioTrace[label].push({ at, samples, count: value.samplesPerChannel, rms, ident });
            samples += value.samplesPerChannel;
            if (rms > 700) {
              onset ??= at;
              toneIds.push(ident);
              if (!emitted && toneIds.length >= 4) {
                // Decode the stable interior, but retain the first audible edge.
                const stable = toneIds.slice(1).sort((a, b) => a - b)[1];
                if (stable > 0) events[label].a.push({ id: stable, at: onset });
                emitted = true;
              }
            } else {
              onset = undefined;
              toneIds = [];
              emitted = false;
            }
          }
          if (video && ident > 0 && ident !== previous) events[label].v.push({ id: ident, at });
          previous = ident;
        }
      })().catch((e) => {
        if (running) errors.push(`${label}:${e.name}`);
      }),
    );
  };
}
try {
  const sync = process.env.PROBE_SYNC === '1';
  const min = Number(process.env.PROBE_MIN_DELAY ?? 0),
    max = Number(process.env.PROBE_MAX_DELAY ?? 0);
  for (const name of names)
    await service.createRoom({
      name,
      emptyTimeout: 30,
      syncStreams: sync,
      minPlayoutDelay: min,
      maxPlayoutDelay: max,
    });
  await join(names[0], 'direct-observer', false, true, observe('direct', 'sync-source'));
  await join(names[1], 'relay-observer', false, true, observe('relay', 'sync-relay'));
  const target = await join(names[1], 'sync-relay', true, false);
  if (process.env.PROBE_PAIRED === '1') {
    const { pairedRoom } = await import(`${process.env.PROBE_APP}/paired-room.mjs`);
    const paired = await pairedRoom(target, {
      token: process.env.PROBE_PAIR_TOKEN,
      onError: (e) => {
        void (async () => {
          const completed = await access(`${out}.done`).then(
            () => true,
            () => false,
          );
          if (running && !(e.message === 'Pair producer disconnected' && completed))
            errors.push('paired:' + e.message);
        })();
      },
      onCancel: (event) => cancellations.push({ identity: 'paired-publisher', ...event }),
      onDiagnostics: (d) => diagnostics.push({ kind: 'paired', ...d }),
    });
    closers.push(paired.close);
    await writeFile(`${out}.handoff.json`, JSON.stringify({ port: paired.port }), {
      mode: 0o600,
      flag: 'wx',
    });
  } else {
    const input = await join(names[0], 'relay-input', false, true);
    closers.push(
      forwardTracks(input, target, 'sync-source', {
        video: true,
        audioStartupTrim: true,
        playbackControl: true,
        forwardTiming: process.env.PROBE_FORWARD_TIMING === '1',
        videoDelayMs: Number(process.env.PROBE_VIDEO_DELAY ?? 200),
        onError: () => errors.push('relay'),
        onDiagnostics: (d) => diagnostics.push(d),
      }),
    );
  }
  console.log('READY');
  for (let n = 0; n < (Number(process.env.PROBE_SECONDS) + 25) * 10; n++) {
    await new Promise((r) => setTimeout(r, 100));
    if (
      await access(`${out}.done`).then(
        () => true,
        () => false,
      )
    )
      break;
  }
} catch (error) {
  errors.push(`setup:${error.name}:${error.message}`);
} finally {
  running = false;
  // Save evidence before native shutdown: a stalled close must not erase a run.
  await writeFile(`${out}.capture.json`, JSON.stringify({ events, frames, audioTrace, stats }), {
    mode: 0o600,
    flag: 'wx',
  });
  async function bounded(label, work) {
    let timer;
    try {
      await Promise.race([
        work,
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(Error(label)), 4000);
        }),
      ]);
    } catch {
      errors.push(`cleanup:${label}`);
    } finally {
      clearTimeout(timer);
    }
  }
  await bounded('readers', Promise.allSettled(readers.map((r) => r.cancel())));
  await bounded('tasks', Promise.allSettled(tasks));
  await bounded('relay', Promise.allSettled(closers.map((c) => c())));
  await bounded('rooms', Promise.allSettled(rooms.map((r) => r.disconnect())));
  for (const name of names) await bounded('room-delete', service.deleteRoom(name));
  const offsets = {};
  for (const label of ['direct', 'relay']) {
    // Use only unambiguous markers. Never zip arrays after a missing marker.
    const rows = [];
    const ids = new Set([...events[label].a, ...events[label].v].map((e) => e.id));
    for (const id of ids) {
      const a = events[label].a.filter((e) => e.id === id),
        v = events[label].v.filter((e) => e.id === id);
      rows.push({
        id,
        audioEdges: a.length,
        videoEdges: v.length,
        ...(a.length === 1 && v.length === 1
          ? { audioAt: a[0].at, videoAt: v[0].at, videoLeadMs: a[0].at - v[0].at }
          : {}),
      });
    }
    offsets[label] = rows;
  }
  for (const label of ['direct', 'relay']) {
    const expected = Math.floor((Number(process.env.PROBE_SECONDS) * 25 - 101) / 75) + 1;
    for (let id = 1; id <= expected; id++) {
      if (process.env.PROBE_INTERRUPT === '1' && id === 4) continue;
      if (!offsets[label].some((x) => x.id === id && 'videoLeadMs' in x))
        errors.push(`marker:${label}:${id}`);
    }
  }
  await bounded('dispose', dispose());
  const result = {
    scope: 'Decoded receiver arrival; excludes native FaceTime and phone playback',
    settings: {
      seconds: Number(process.env.PROBE_SECONDS),
      videoDelayMs: Number(process.env.PROBE_VIDEO_DELAY ?? 200),
      route: process.env.PROBE_PAIRED === '1' ? 'local-paired-handoff' : 'relay',
      forwardTiming: process.env.PROBE_FORWARD_TIMING === '1',
      syncStreams: process.env.PROBE_SYNC === '1',
      minDelay: Number(process.env.PROBE_MIN_DELAY ?? 0),
      maxDelay: Number(process.env.PROBE_MAX_DELAY ?? 0),
      interrupt: process.env.PROBE_INTERRUPT === '1',
      sourceStalls: process.env.PROBE_STALLS === '1',
    },
    offsets,
    errors,
    events,
    frames,
    audioTrace,
    stats,
    diagnostics,
    lifecycle,
    cancellations,
  };
  await writeFile(`${out}.json`, JSON.stringify(result), { mode: 0o600, flag: 'wx' });
  console.log(
    JSON.stringify({
      out,
      errors,
      markers: Object.fromEntries(Object.entries(offsets).map(([k, v]) => [k, v.length])),
    }),
  );
  // Only this disposable fixture process; production is never spawned here.
  process.exit(errors.length ? 2 : 0);
}
