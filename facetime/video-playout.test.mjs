import test from 'node:test';
import assert from 'node:assert/strict';
import { VideoPlayout, videoDelay } from './video-playout.mjs';

function clock() {
  let time = 0,
    id = 0;
  const pending = new Map();
  return {
    now: () => time,
    schedule: (fn, ms) => {
      pending.set(++id, { fn, due: time + ms });
      return id;
    },
    cancel: (id) => pending.delete(id),
    jump(ms) {
      time += ms;
    },
    drain() {
      for (;;) {
        const next = [...pending].find(([, job]) => job.due <= time);
        if (!next) break;
        pending.delete(next[0]);
        next[1].fn();
      }
    },
    get size() {
      return pending.size;
    },
  };
}

test('paced 24 FPS video retains cadence without postponing the audio path', () => {
  const c = clock(),
    received = [];
  const p = new VideoPlayout((frame) => received.push({ frame, at: c.now() }), 200, assert.fail, c);
  for (let i = 0; i < 48; i++) {
    p.push(i);
    c.jump(1000 / 24);
    c.drain();
  }
  for (let i = 0; i < 5; i++) {
    c.jump(1000 / 24);
    c.drain();
  }
  assert.deepEqual(
    received.map((x) => x.frame),
    Array.from({ length: 48 }, (_, i) => i),
  );
  assert.ok(received.every((x, i) => x.at >= (i * 1000) / 24 + 200 - 1e-9));
  assert.equal(c.size, 0);
});

test('an event-loop stall discards expired video instead of replaying a burst', () => {
  const c = clock(),
    received = [];
  const p = new VideoPlayout((x) => received.push(x), 200, assert.fail, c);
  for (let i = 0; i < 30; i++) {
    p.push(i);
    c.jump(10);
  }
  assert.equal(p.queue.length, 8);
  c.jump(200);
  c.drain();
  assert.deepEqual(received, [29]);
  assert.equal(c.size, 0);
});

test('mute or close drops waiting frames and cancels pending capture', () => {
  const c = clock(),
    received = [];
  const p = new VideoPlayout((x) => received.push(x), 200, assert.fail, c);
  p.push('old speaking frame');
  p.close();
  c.jump(1000);
  c.drain();
  p.push('late');
  assert.deepEqual(received, []);
  assert.equal(c.size, 0);
  assert.equal(p.queue.length, 0);
});

test('zero delay remains immediate and invalid delays fail closed', () => {
  const received = [];
  const p = new VideoPlayout((x) => received.push(x), 0, assert.fail);
  p.push('frame');
  assert.deepEqual(received, ['frame']);
  for (const value of [-1, 251, NaN, Infinity, 'oops']) assert.throws(() => videoDelay(value));
});

test('timer capture failures release the queue and report once', () => {
  const c = clock();
  let errors = 0;
  const p = new VideoPlayout(
    () => {
      throw Error('closed source');
    },
    200,
    () => errors++,
    c,
  );
  p.push(1);
  p.push(2);
  c.jump(250);
  c.drain();
  p.push(3);
  assert.equal(errors, 1);
  assert.equal(p.queue.length, 0);
  assert.equal(c.size, 0);
});
