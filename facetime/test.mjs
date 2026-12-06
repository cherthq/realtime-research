import test from 'node:test';
import assert from 'node:assert/strict';
import { startSession } from './session.mjs';
import { CharacterClient } from './characters.mjs';

const room = {
  id: 'session-01',
  session_key: 'example',
  connection: { url: 'wss://example.invalid', token: 'fixture' },
};

test('hang-up aborts the in-flight start and leaves a tombstone without recovery', async () => {
  const controller = new AbortController(),
    calls = [];
  await assert.rejects(
    startSession(
      'http://localhost',
      async (url, options) => {
        calls.push({ url, options });
        if (url.endsWith('/api/sessions')) {
          const pending = new Promise((_, reject) =>
            options.signal.addEventListener('abort', () => reject(options.signal.reason)),
          );
          controller.abort();
          return pending;
        }
        assert.match(url, /call-start\/cancel$/);
        assert.equal(options.signal.aborted, false);
        return Response.json({ cancelled: true, cleanup_pending: true });
      },
      { signal: controller.signal },
    ),
    { name: 'AbortError' },
  );
  assert.equal(calls.length, 2);
  assert.equal(calls[0].options.headers['x-start-key'], calls[1].options.headers['x-start-key']);
});

test('direct-room start remains authenticated and recovers the same CLI room', async () => {
  const calls = [],
    directRoom = { room: 'cli-room', caller: 'chert-bridge-1', control: 'control', video: true };
  const session = await startSession(
    undefined,
    async (url, options) => {
      calls.push({ url, options });
      if (calls.length === 1) throw Error('lost response');
      return Response.json({ ...room, connection: undefined, transport: 'direct' });
    },
    { directRoom, configToken: 'x'.repeat(32) },
  );
  assert.match(calls[0].url, /facetime\/direct\/start$/);
  assert.match(calls[1].url, /facetime\/direct\/recover$/);
  assert.deepEqual(JSON.parse(calls[1].options.body), directRoom);
  assert.equal(calls[0].options.headers['x-start-key'], calls[1].options.headers['x-start-key']);
  assert.equal(session.transport, 'direct');
  assert.equal(session.publisherIdentity, 'chert-avatar-session-01');
  await assert.rejects(startSession(undefined, undefined, { directRoom }), /configuration token/);
});

test('recover an uncertain start without allocating a second avatar session', async () => {
  const calls = [];
  const session = await startSession('http://127.0.0.1:18837', async (url, opt) => {
    calls.push({ url, opt });
    if (calls.length === 1) throw new TypeError('lost response');
    if (calls.length === 2) return Response.json(room);
    return new Response(null, { status: 204 });
  });
  assert.deepEqual(session.connection, room.connection);
  assert.match(calls[1].url, /\/recover$/);
  assert.match(calls[0].opt.headers['x-start-key'], /^[a-f0-9]{64}$/);
  assert.equal(calls[1].opt.headers['x-start-key'], calls[0].opt.headers['x-start-key']);
  assert.equal(calls[0].opt.body, calls[1].opt.body);
  await session.close();
  assert.equal(calls[2].opt.headers['x-session-key'], 'example');
  assert.equal(calls[2].opt.method, 'DELETE');
});

test('busy GPU declines without reclaiming the current session', async () => {
  let count = 0;
  await assert.rejects(
    startSession('http://127.0.0.1:18837', async () => {
      count++;
      return new Response(null, { status: 409 });
    }),
    /409/,
  );
  assert.equal(count, 1);
});

test('queued call keeps one receipt and starts only when its FIFO offer is ready', async () => {
  const calls = [],
    positions = [];
  const replies = [
    Response.json({ queued: true, state: 'waiting', position: 1 }, { status: 202 }),
    Response.json({ state: 'waiting', position: 1 }),
    Response.json({ state: 'ready', position: 0 }),
    Response.json(room),
  ];
  const session = await startSession(
    undefined,
    async (url, options) => {
      calls.push({ url, options });
      return replies.shift();
    },
    { wait: async () => {}, onQueued: (p) => positions.push(p.position) },
  );
  assert.deepEqual(positions, [1, 1]);
  assert.equal(calls[0].options.headers['x-start-key'], calls[3].options.headers['x-start-key']);
  assert.equal(calls[1].options.headers['x-queue-key'], calls[0].options.headers['x-start-key']);
  assert.deepEqual(session.connection, room.connection);
});

test('direct queue retires waiting media before allocating one publisher', async () => {
  const events = [],
    calls = [],
    directRoom = { room: 'cli-room', caller: 'chert-bridge-1', control: 'control', video: true };
  let polled = false;
  const session = await startSession(
    undefined,
    async (url, options) => {
      calls.push({ url, options });
      if (url.endsWith('/api/queue')) {
        polled = true;
        return Response.json({ state: 'ready' });
      }
      if (!polled)
        return Response.json({ queued: true, state: 'waiting', position: 1 }, { status: 202 });
      assert.deepEqual(events, ['waiting', 'unpublished']);
      return Response.json({ id: 'direct', session_key: 'secret', transport: 'direct' });
    },
    {
      directRoom,
      configToken: 'x'.repeat(32),
      wait: async () => {},
      onQueued: async () => events.push('waiting'),
      onReady: async () => events.push('unpublished'),
    },
  );
  assert.equal(session.transport, 'direct');
  assert.equal(calls[0].options.body, calls[2].options.body);
  assert.equal(calls[0].options.headers['x-start-key'], calls[2].options.headers['x-start-key']);
});

test('failed waiting-track retirement cannot start a direct worker', async () => {
  const events = [];
  await assert.rejects(
    startSession(
      undefined,
      async (url, options) => {
        events.push(options.method + ' ' + url);
        if (options.method === 'DELETE') return Response.json({ left: true });
        if (url.endsWith('/api/queue')) return Response.json({ state: 'ready' });
        return Response.json({ queued: true, state: 'waiting', position: 1 }, { status: 202 });
      },
      {
        directRoom: { room: 'cli', caller: 'chert-bridge-1', control: 'control' },
        configToken: 'x'.repeat(32),
        wait: async () => {},
        onReady: async () => {
          throw Error('unpublish failed');
        },
      },
    ),
    /unpublish failed/,
  );
  assert.equal(events.filter((x) => x.includes('/direct/start')).length, 1);
  assert.match(events.at(-1), /^DELETE .*\/api\/queue$/);
});

test('hanging up in the queue immediately abandons its ticket without allocating a call', async () => {
  const abort = new AbortController(),
    calls = [];
  await assert.rejects(
    startSession(
      undefined,
      async (url, options) => {
        calls.push({ url, options });
        if (url.endsWith('/api/call-start/cancel')) return Response.json({ cancelled: true });
        return Response.json({ queued: true, state: 'waiting', position: 1 }, { status: 202 });
      },
      {
        signal: abort.signal,
        wait: async () => abort.signal.throwIfAborted(),
        onQueued: () => abort.abort(),
      },
    ),
    /abort/i,
  );
  assert.equal(calls.length, 2);
  assert.equal(calls[1].options.method, 'POST');
  assert.match(calls[1].url, /\/api\/call-start\/cancel$/);
});

test('selected character survives uncertain call start without leaking admin token into body', async () => {
  const calls = [],
    token = 'private-test-' + 'a'.repeat(32);
  const session = await startSession(
    'http://127.0.0.1:18837',
    async (url, opt) => {
      calls.push({ url, opt });
      if (calls.length === 1) throw new TypeError('lost response');
      return Response.json(room);
    },
    { character: 'maya', line: 'line-2', configToken: token },
  );
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0].opt.headers, calls[1].opt.headers);
  assert.equal(calls[1].opt.headers['x-character-id'], 'maya');
  assert.equal(calls[1].opt.headers['x-chert-line-id'], 'line-2');
  assert.equal(calls[1].opt.headers['x-avatar-config-token'], token);
  assert.equal(calls[1].opt.redirect, 'error');
  assert.ok(!calls[1].opt.body.includes(token));
  assert.deepEqual(session.connection, room.connection);
});

test('configuration secrets cannot be sent to HTTP remote origins or redirects', async () => {
  const token = 'private-test-' + 'a'.repeat(32);
  assert.throws(() => new CharacterClient({ origin: 'http://example.org', token }), /HTTPS/);
  await assert.rejects(
    startSession('http://example.org', undefined, { character: 'maya', configToken: token }),
    /HTTPS/,
  );
  await assert.rejects(
    startSession(undefined, undefined, { character: 'maya' }),
    /configuration token/,
  );
  const calls = [];
  const client = new CharacterClient({
    token,
    fetcher: async (url, opt) => {
      calls.push({ url, opt });
      return Response.json({ revision: 1 });
    },
  });
  await client.importCharacter('maya', {
    image: 'data:image/png;base64,example',
    prompt: 'Calm.',
    voice: 'cedar',
  });
  await client.useCharacter('maya', 'line-2');
  assert.equal(JSON.parse(calls[0].opt.body).expectedRevision, 0);
  assert.equal(JSON.parse(calls[1].opt.body).line_id, 'line-2');
  assert.equal(calls[0].opt.redirect, 'error');
});
