import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { greetOnBridgeReady } from './greet.mjs';
import { startSession } from './session.mjs';

test('wait for explicit bridge-ready, greet once and detach the listener', () => {
  const room = new EventEmitter();
  let calls = 0;
  greetOnBridgeReady(room, () => calls++);
  for (const metadata of ['{}', 'invalid', '{"chert_bridge_ready":false}']) {
    room.metadata = metadata;
    room.emit('roomMetadataChanged');
  }
  assert.equal(calls, 0);
  room.metadata = '{"chert_bridge_ready":true}';
  room.emit('roomMetadataChanged');
  room.emit('roomMetadataChanged');
  assert.equal(calls, 1);
  assert.equal(room.listenerCount('roomMetadataChanged'), 0);
});

test('a ready signal received during session setup is handled once afterward', () => {
  const room = new EventEmitter();
  room.metadata = '{"chert_bridge_ready":true}';
  let calls = 0;
  greetOnBridgeReady(room, () => calls++);
  room.emit('roomMetadataChanged');
  assert.equal(calls, 1);
});

test('hangup before bridge-ready cancels the greeting', () => {
  const room = new EventEmitter();
  let calls = 0;
  const close = greetOnBridgeReady(room, () => calls++);
  close();
  room.metadata = '{"chert_bridge_ready":true}';
  room.emit('roomMetadataChanged');
  assert.equal(calls, 0);
});

test('caller-first never greets on an already ready or reconnected bridge', () => {
  for (const initiallyReady of [false, true]) {
    const room = new EventEmitter();
    room.metadata = JSON.stringify({ chert_bridge_ready: initiallyReady });
    let calls = 0;
    const close = greetOnBridgeReady(room, () => calls++, { enabled: false });
    room.metadata = '{"chert_bridge_ready":true}';
    room.emit('roomMetadataChanged');
    room.emit('roomMetadataChanged');
    close();
    close();
    assert.equal(calls, 0);
    assert.equal(room.listenerCount('roomMetadataChanged'), 0);
  }
});

test('lost greeting response retries the same authenticated endpoint without redirects', async () => {
  const calls = [];
  const s = await startSession(undefined, async (url, opt) => {
    calls.push({ url, opt });
    if (calls.length === 1)
      return Response.json({ id: 's1', session_key: 'fixture-key', connection: {} });
    if (calls.length === 2) throw Error('lost reply');
    return Response.json({ greeting_requested: true });
  });
  await s.greet();
  assert.equal(calls.length, 3);
  assert.equal(calls[1].url, calls[2].url);
  assert.ok(calls[2].url.endsWith('/api/sessions/s1/greet'));
  assert.equal(calls[2].opt.headers['x-session-key'], 'fixture-key');
  assert.equal(calls[2].opt.redirect, 'error');
});

test('rejected greeting is surfaced and never creates another session', async () => {
  let calls = 0;
  const s = await startSession(undefined, async () =>
    ++calls === 1
      ? Response.json({ id: 's1', session_key: 'fixture-key', connection: {} })
      : new Response(null, { status: 403 }),
  );
  await assert.rejects(s.greet(), /unavailable/);
  assert.equal(calls, 2);
});
