import test from 'node:test';
import assert from 'node:assert/strict';
import { AudioRelay } from './audio-relay.mjs';

const frame = (n = 0) => ({
  sampleRate: 48000,
  samplesPerChannel: 960,
  data: new Int16Array(960).fill(n),
});

test('slow negotiation cannot retain seconds of zero input and one-bit codec noise', async () => {
  let now = 0;
  const output = [],
    errors = [];
  const relay = new AudioRelay(
    (f) => output.push(f),
    (e) => errors.push(e),
    { now: () => now },
  );
  for (let n = 0; n < 75; n++) {
    now += 20;
    relay.push(frame((n % 3) - 1));
  }
  assert.equal(relay.bufferedMs, 80);
  assert.equal(relay.metrics.trimmedStartupSilenceMs, 1420);
  relay.published();
  await relay.drained();
  relay.push(frame(17));
  await relay.drained();
  assert.equal(output.length, 5);
  assert.equal(output.at(-1).data[0], 17);
  assert.equal(relay.metrics.publicationMs, 1500);
  assert.deepEqual(errors, []);
});

test('one sample above the measured codec floor preserves every following sample and pause', async () => {
  const output = [];
  const relay = new AudioRelay((f) => output.push(f), assert.fail);
  const quiet = frame();
  quiet.data[600] = 2;
  const input = [quiet, ...Array.from({ length: 60 }, () => frame()), frame(9)];
  input.forEach((f) => relay.push(f));
  relay.published();
  await relay.drained();
  assert.deepEqual(output, input);
  assert.equal(relay.metrics.trimmedStartupSilenceMs, 0);
});

test('publication ends silence trimming and capture stays serial under backpressure', async () => {
  let release,
    inFlight = 0,
    peak = 0;
  const output = [];
  const relay = new AudioRelay(async (f) => {
    peak = Math.max(peak, ++inFlight);
    if (!release)
      await new Promise((r) => {
        release = r;
      });
    output.push(f);
    inFlight--;
  }, assert.fail);
  relay.published();
  const input = Array.from({ length: 50 }, (_, i) => frame(i === 0 ? 2 : 0));
  input.forEach((f) => relay.push(f));
  release();
  await relay.drained();
  assert.equal(peak, 1);
  assert.deepEqual(output, input);
  assert.equal(relay.metrics.trimmedStartupSilenceMs, 0);
});

test('close discards pending work without republishing a cancelled tail', async () => {
  let release;
  const output = [];
  const relay = new AudioRelay(async (f) => {
    await new Promise((r) => {
      release = r;
    });
    output.push(f);
  }, assert.fail);
  relay.published();
  relay.push(frame(1));
  relay.push(frame(2));
  relay.close();
  release();
  await relay.drained();
  relay.push(frame(3));
  relay.published();
  assert.deepEqual(
    output.map((f) => f.data[0]),
    [1],
  );
  assert.equal(relay.bufferedMs, 0);
});

test('persistent failure is bounded and reported rather than silently dropping words', () => {
  const errors = [];
  const relay = new AudioRelay(assert.fail, (e) => errors.push(e), { maxBufferedMs: 100 });
  for (let n = 0; n < 10; n++) relay.push(frame(2));
  assert.equal(errors.length, 1);
  assert.equal(relay.closed, true);
  assert.equal(relay.queue.length, 0);
});

test('failed capture reports once and cannot leave a queue running', async () => {
  const errors = [];
  const relay = new AudioRelay(
    async () => {
      throw new Error('source closed');
    },
    (e) => errors.push(e),
  );
  relay.published();
  relay.push(frame(8));
  relay.push(frame(9));
  await relay.drained();
  assert.equal(errors.length, 1);
  assert.equal(relay.closed, true);
  assert.equal(relay.queue.length, 0);
});

test('late publication after close captures nothing', async () => {
  const relay = new AudioRelay(assert.fail, assert.fail);
  relay.push(frame(50));
  relay.close();
  relay.published();
  await relay.drained();
  assert.equal(relay.metrics.capturedFrames, 0);
});
