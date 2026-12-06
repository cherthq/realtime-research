import { fileURLToPath } from 'node:url';
import { randomBytes } from 'node:crypto';
import { AutoSubscribe, cli, defineAgent, ServerOptions } from '@livekit/agents';
import { Room, RoomEvent } from '@livekit/rtc-node';
import { agentName, startSession } from './session.mjs';
import { forwardTracks } from './media.mjs';
import { greetOnBridgeReady } from './greet.mjs';
import { watchTransport } from './transport-stats.mjs';
import { waitingRoom } from './waiting-room.mjs';

export default defineAgent({
  entry: async (ctx) => {
    const room = ctx.room;
    const inner = new Room();
    const pairedMode = process.env.CHERT_MEDIA_TRANSPORT === 'paired';
    const direct = pairedMode || process.env.CHERT_MEDIA_TRANSPORT === 'direct';
    let ended = false,
      active,
      setup,
      stopGreeting,
      waiting,
      paired;
    const pending = new AbortController();
    const forwards = [];
    const stop = () => {
      if (ended) return;
      ended = true;
      pending.abort();
      stopGreeting?.();
      ctx.shutdown('FaceTime call ended');
    };
    const isBridge = (p) => p.identity.startsWith('chert-bridge-');
    async function join(p) {
      if (ended || !isBridge(p) || setup) return;
      setup = (async () => {
        // A standby dispatch holds neither a GPU slot nor a billable voice session.
        const meta = JSON.parse(ctx.job.metadata || '{}');
        const video = meta.media?.video !== false;
        let handoff;
        if (pairedMode) {
          const { pairedRoom } = await import('./paired-room.mjs');
          const token = randomBytes(32).toString('hex');
          paired = await pairedRoom(room, {
            token,
            video,
            deferPublication: true,
            onError: stop,
            onDiagnostics: (metrics) =>
              console.info(JSON.stringify({ event: 'paired_handoff', ...metrics })),
          });
          handoff = { port: paired.port, token };
          if (ended) return;
        }
        active = await startSession(
          process.env.CHERT_AVATAR_ORIGIN || 'http://127.0.0.1:18837',
          fetch,
          {
            character: meta.character_id || process.env.CHERT_CHARACTER_ID,
            line: process.env.CHERT_AVATAR_CONFIG_TOKEN
              ? meta.line_id || process.env.CHERT_LINE_ID
              : undefined,
            configToken: process.env.CHERT_AVATAR_CONFIG_TOKEN,
            directRoom: direct
              ? {
                  room: room.name,
                  caller: p.identity,
                  control: room.localParticipant.identity,
                  video,
                  ...(handoff ? { paired: handoff } : {}),
                }
              : undefined,
            signal: pending.signal,
            onReady: async () => {
              await waiting?.close();
              waiting = undefined;
            },
            onQueued: async (place) => {
              if (ended) return;
              waiting ||= await waitingRoom(room, { video, onError: stop });
              await waiting.update(place.position);
            },
          },
        );
        await waiting?.close();
        if (ended) return;
        forwards.push(watchTransport(room, 'caller-room'));
        if (!direct) {
          await inner.connect(active.connection.url, active.connection.token, {
            autoSubscribe: true,
            dynacast: false,
          });
          if (ended) return;
          forwards.push(watchTransport(inner, 'avatar-room'));
          forwards.push(
            forwardTracks(inner, room, 'avatar', {
              video,
              onError: stop,
              audioStartupTrim: true,
              playbackControl: true,
              getControl: () => active.control(),
              onDiagnostics: (metrics) =>
                console.info(JSON.stringify({ event: 'avatar_audio_relay', ...metrics })),
              videoDelayMs: process.env.CHERT_VIDEO_SYNC_DELAY_MS || 0,
              videoProfile: process.env.CHERT_VIDEO_PROFILE || 'standard',
            }),
          );
          forwards.push(forwardTracks(room, inner, p.identity, { video, onError: stop }));
        }
        stopGreeting = greetOnBridgeReady(
          room,
          () => {
            if (ended) return;
            active
              .greet()
              .then(() => console.info('FaceTime greeting requested'))
              .catch(() => {
                console.error('Could not request the FaceTime greeting');
                stop();
              });
          },
          { enabled: process.env.CHERT_AUTO_GREET === '1' },
        );
      })().catch(() => {
        console.error('Could not prepare the FaceTime avatar session');
        stop();
      });
    }
    room.on(RoomEvent.ParticipantConnected, join);
    room.on(RoomEvent.ParticipantDisconnected, (p) => {
      if (isBridge(p) || p.identity === active?.publisherIdentity) stop();
    });
    inner.on(RoomEvent.Disconnected, stop);
    ctx.addShutdownCallback(async () => {
      ended = true;
      pending.abort();
      stopGreeting?.();
      await setup;
      await waiting?.close();
      await Promise.allSettled(forwards.map((close) => close()));
      await inner.disconnect().catch(() => {});
      try {
        if (active) await active.close();
      } finally {
        await paired?.close();
      }
    });
    // A direct call's worker consumes the caller and publishes to the bridge.
    // Keep control/signalling without another unused decoder on this agent.
    await ctx.connect(
      undefined,
      direct ? AutoSubscribe.SUBSCRIBE_NONE : AutoSubscribe.SUBSCRIBE_ALL,
    );
    for (const p of room.remoteParticipants.values()) await join(p);
  },
});

cli.runApp(
  new ServerOptions({
    agent: fileURLToPath(import.meta.url),
    agentName,
    numIdleProcesses: 2,
    host: '127.0.0.1',
    port: 18839,
  }),
);
