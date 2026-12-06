import test from 'node:test';
import assert from 'node:assert/strict';
import { createByorHandler } from './byor-handler.mjs';

const token = 'test-only-private-token-' + 'a'.repeat(32);
function call() {
  const now = Date.now();
  return {
    operation_id: 'operation',
    project_id: 'project',
    line_id: 'line',
    call_id: 'call',
    request_id: 'request',
    deadline_at: now + 4000,
    prepare_deadline_at: now + 3500,
    maximum_session_expires_at: now + 600000,
    media: { audio: true, video: true },
    from: { phone: 'not needed by owner' },
  };
}

test('callbacks send bounded scoped requests and never forward caller identity data or keys in JSON', async () => {
  const requests = [];
  const handler = createByorHandler({
    token,
    character: 'maya',
    videoProfile: 'constrained',
    fetcher: async (url, opt) => {
      requests.push({ url, opt });
      return Response.json(url.endsWith('health') ? { status: 'available' } : { action: 'accept' });
    },
  });
  assert.equal(requests.length, 0);
  assert.equal(await handler.health(), 'available');
  await handler.prepare(call(), { remaining_ms: 3000, signal: new AbortController().signal });
  const p = JSON.parse(requests[1].opt.body);
  assert.equal(p.call.character_id, 'maya');
  assert.equal(p.call.video_profile, 'constrained');
  assert.equal(p.call.from, undefined);
  assert.ok(!requests[1].opt.body.includes(token));
  assert.equal(requests[1].opt.headers['x-avatar-config-token'], token);
  assert.equal(requests[1].opt.redirect, 'error');
});

test('uncertain preparation requests cancellation, never another preparation', async () => {
  const paths = [];
  const handler = createByorHandler({
    token,
    fetcher: async (url, opt) => {
      paths.push({ path: url.split('/').at(-1), body: JSON.parse(opt.body) });
      throw new Error('network failure containing sensitive details');
    },
  });
  assert.deepEqual(
    await handler.prepare(call(), { remaining_ms: 3000, signal: new AbortController().signal }),
    { action: 'decline' },
  );
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(
    paths.map((p) => p.path),
    ['prepare', 'recover'],
  );
  assert.deepEqual(paths[0].body.call, paths[1].body.call);
  assert.equal(paths[1].body.context.cancel_requested, true);
});

test('unknown recovery and failed delivery are not acknowledged as cleaned', async () => {
  const handler = createByorHandler({
    token,
    fetcher: async () => new Response('', { status: 503 }),
  });
  assert.equal(await handler.health(), 'unknown');
  assert.deepEqual(await handler.recover(call(), { acceptance: 'unknown' }), {
    settled: false,
    cleanup: 'unknown',
  });
  assert.deepEqual(await handler.lifecycle(call(), { event_id: 'end', transition: 'ended' }, {}), {
    acknowledged: false,
  });
});

test('expired or cancelled preparations perform no allocation request', async () => {
  let requests = 0;
  const handler = createByorHandler({
    token,
    fetcher: async () => {
      requests++;
      return Response.json({});
    },
  });
  const abort = new AbortController();
  abort.abort();
  assert.deepEqual(await handler.prepare(call(), { remaining_ms: 3000, signal: abort.signal }), {
    action: 'decline',
  });
  assert.deepEqual(
    await handler.prepare(call(), { remaining_ms: 0, signal: new AbortController().signal }),
    { action: 'decline' },
  );
  assert.equal(requests, 0);
});

test('a late successful HTTP response cannot override transport cancellation', async () => {
  const paths = [],
    abort = new AbortController();
  const handler = createByorHandler({
    token,
    fetcher: async (url) => {
      paths.push(url.split('/').at(-1));
      abort.abort();
      return Response.json({ action: 'accept', ready: true });
    },
  });
  assert.deepEqual(await handler.prepare(call(), { remaining_ms: 3000, signal: abort.signal }), {
    action: 'decline',
  });
  assert.deepEqual(paths, ['prepare', 'recover']);
});

test('remote plaintext origins and invalid private configuration fail before IO', () => {
  assert.throws(() => createByorHandler({ origin: 'http://example.org', token }), /HTTPS/);
  assert.throws(() => createByorHandler({ token: 'short' }), /private configuration/);
});
