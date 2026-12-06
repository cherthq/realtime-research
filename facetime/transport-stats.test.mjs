import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate as settle } from 'node:timers/promises';
import { TransportStats, watchTransport } from './transport-stats.mjs';

test('transport logs contain only allowlisted counters, never peer addresses or tokens', async (t) => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const messages = [];
  const room = {
    isConnected: true,
    getRtcStats: async () => ({
      publisherStats: [
        {
          stats: {
            case: 'inboundRtp',
            value: {
              stream: { kind: 'audio', ssrc: 123 },
              received: { packetsLost: 3n, jitter: 0.002, address: 'PRIVATE_ADDRESS' },
              inbound: { concealedSamples: 480n, trackIdentifier: 'PRIVATE_TRACK' },
            },
          },
        },
        { stats: { case: 'candidatePair', value: { address: 'PRIVATE_ADDRESS' } } },
      ],
      unexpected: [{ secret: 'PRIVATE_TOKEN' }],
    }),
  };
  const close = watchTransport(room, 'caller-room', (text) => messages.push(JSON.parse(text)));
  t.mock.timers.tick(5000);
  await settle();
  assert.deepEqual(messages[0].rows, [
    {
      direction: 'publisherStats',
      type: 'inboundRtp',
      kind: 'audio',
      stream: 'stream-1',
      packetsLost: 3,
      jitter: 0.002,
      concealedSamples: 480,
    },
  ]);
  assert.equal(JSON.stringify(messages).includes('PRIVATE'), false);
  close();
  t.mock.timers.tick(5000);
  await settle();
  assert.equal(messages.length, 1);
});

function snapshot(id, inbound, { timestamp = 1n, ssrc = 9, kind = 'audio' } = {}) {
  return {
    subscriberStats: [
      {
        stats: {
          case: 'inboundRtp',
          value: {
            rtc: { id, timestamp },
            stream: { kind, ssrc },
            inbound,
          },
        },
      },
    ],
  };
}

test('recovery deltas remain exact above JS integer precision and omit unsupported fields', () => {
  const stats = new TransportStats(),
    large = 2n ** 60n;
  stats.snapshot(
    snapshot('PRIVATE', {
      removedSamplesForAcceleration: large,
      jitterBufferDelay: 48,
      jitterBufferEmittedCount: 48000n,
    }),
    100,
  );
  const [row] = stats.snapshot(
    snapshot(
      'PRIVATE',
      {
        removedSamplesForAcceleration: large + 480n,
        jitterBufferDelay: 96,
        jitterBufferEmittedCount: 96000n,
      },
      { timestamp: 2n },
    ),
    1370,
  );
  assert.equal(row.removedSamplesForAcceleration, (large + 480n).toString());
  assert.equal(row.delta.removedSamplesForAcceleration, 480);
  assert.equal(row.intervalMs, 1270);
  assert.equal(row.bufferMeanMs, 1);
  assert.equal('concealedSamples' in row, false);
  assert.equal('insertedSamplesForDeceleration' in row.delta, false);
  assert.equal(JSON.stringify(row).includes('PRIVATE'), false);
});

test('stream replacement and reset never produce false negative recovery deltas', () => {
  const stats = new TransportStats();
  const [a] = stats.snapshot(snapshot('a', { totalSamplesReceived: 1000n }), 100);
  const [b] = stats.snapshot(snapshot('b', { totalSamplesReceived: 2000n }), 200);
  assert.notEqual(a.stream, b.stream);
  assert.equal(b.delta, undefined);
  const [reset] = stats.snapshot(
    snapshot('b', { totalSamplesReceived: 2n }, { timestamp: 2n }),
    300,
  );
  assert.equal(reset.counterReset, true);
  assert.equal(reset.delta, undefined);
  assert.notEqual(reset.stream, b.stream);
  const [next] = stats.snapshot(
    snapshot('b', { totalSamplesReceived: 482n }, { timestamp: 3n }),
    400,
  );
  assert.equal(next.delta.totalSamplesReceived, 480);
});

test('missing fields, reports and stale timestamps cannot manufacture interval values', () => {
  const stats = new TransportStats();
  stats.snapshot(snapshot('a', { concealedSamples: 5n }), 100);
  assert.equal(stats.snapshot(snapshot('a', { concealedSamples: 9n }), 200)[0].delta, undefined);
  const row = stats.snapshot(
    snapshot('a', { removedSamplesForAcceleration: 3n }, { timestamp: 2n }),
    300,
  )[0];
  assert.deepEqual(row.delta, {});
  stats.snapshot({}, 400);
  assert.equal(
    stats.snapshot(snapshot('a', { concealedSamples: 15n }, { timestamp: 3n }), 500)[0].delta,
    undefined,
  );
});

test('late packets can reduce cumulative packet loss without resetting other counters', () => {
  const stats = new TransportStats();
  stats.snapshot(snapshot('a', { packetsLost: 7n, totalSamplesReceived: 1000n }), 100);
  const [row] = stats.snapshot(
    snapshot('a', { packetsLost: 5n, totalSamplesReceived: 1480n }, { timestamp: 2n }),
    200,
  );
  assert.equal(row.counterReset, undefined);
  assert.equal(row.delta.packetsLost, -2);
  assert.equal(row.delta.totalSamplesReceived, 480);
});

test('out-of-order reports cannot reset a stream or hide recovery on the next fresh report', () => {
  const stats = new TransportStats();
  const [first] = stats.snapshot(
    snapshot('a', { removedSamplesForAcceleration: 100n }, { timestamp: 10n }),
    100,
  );
  const [stale] = stats.snapshot(
    snapshot('a', { removedSamplesForAcceleration: 1n }, { timestamp: 9n }),
    200,
  );
  assert.equal(stale.stale, true);
  assert.equal(stale.counterReset, undefined);
  assert.equal(stale.stream, first.stream);
  assert.equal(stale.delta, undefined);
  const [fresh] = stats.snapshot(
    snapshot('a', { removedSamplesForAcceleration: 150n }, { timestamp: 11n }),
    300,
  );
  assert.equal(fresh.delta.removedSamplesForAcceleration, 50);
  assert.equal(fresh.intervalMs, 200);
  assert.equal(fresh.stream, first.stream);
});

test('diagnostic cadence is opt-in, bounded and survives a failing reporter', async (t) => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  let calls = 0;
  const room = {
    isConnected: true,
    getRtcStats: async () => {
      calls++;
      return {};
    },
  };
  assert.throws(() => watchTransport(room, 'test', () => {}, { intervalMs: 0 }), RangeError);
  const close = watchTransport(
    room,
    'test',
    () => {
      throw Error('disk full');
    },
    { intervalMs: 1000 },
  );
  t.mock.timers.tick(1000);
  await settle();
  t.mock.timers.tick(1000);
  await settle();
  assert.equal(calls, 2);
  close();
});

test('slow stats do not overlap and a late result after close is ignored', async (t) => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  let calls = 0,
    resolve;
  const messages = [];
  const room = {
    isConnected: true,
    getRtcStats: () => {
      calls++;
      return new Promise((done) => {
        resolve = done;
      });
    },
  };
  const close = watchTransport(room, 'avatar-room', (text) => messages.push(text));
  t.mock.timers.tick(20000);
  assert.equal(calls, 1);
  close();
  resolve({});
  await settle();
  assert.deepEqual(messages, []);
});

test('playout estimates omit uninitialized and invalid values without inventing a sync verdict', () => {
  for (const value of [undefined, 0, -1, NaN, Infinity]) {
    const row = new TransportStats().snapshot(
      snapshot('secret', { estimatedPlayoutTimestamp: value }),
    )[0];
    assert.equal('estimatedPlayoutTimestamp' in row, false);
  }
  const row = new TransportStats().snapshot(
    snapshot('secret', { estimatedPlayoutTimestamp: 1000123.25 }),
  )[0];
  assert.equal(row.estimatedPlayoutTimestamp, 1000123.25);
  assert.equal('avOffsetMs' in row, false);
});

test('media playout counters link through private aliases and use interval sample counts', () => {
  const stats = new TransportStats();
  const report = (stamp, count, delay) => ({
    subscriberStats: [
      ...snapshot('PRIVATE_TRACK', { playoutId: 'PRIVATE_DEVICE' }).subscriberStats,
      {
        stats: {
          case: 'mediaPlayout',
          value: {
            rtc: { id: 'PRIVATE_DEVICE', timestamp: stamp },
            audioPlayout: {
              kind: 'audio',
              totalSamplesCount: count,
              totalPlayoutDelay: delay,
              synthesizedSamplesDuration: 0.02,
              address: 'PRIVATE_ADDRESS',
            },
          },
        },
      },
    ],
  });
  const a = stats.snapshot(report(1n, 48000n, 480), 100);
  const b = stats.snapshot(report(2n, 96000n, 1440), 1100);
  assert.equal(a[0].playout, a[1].playout);
  assert.equal(b[1].playout, a[1].playout);
  assert.equal(b[1].playoutMeanMs, 20);
  assert.equal(b[1].delta.totalSamplesCount, 48000);
  assert.equal(JSON.stringify(b).includes('PRIVATE'), false);
  const reset = stats.snapshot(report(3n, 10n, 0.1), 2100)[1];
  assert.equal(reset.counterReset, true);
  assert.equal(reset.playoutMeanMs, undefined);
});

test('playout identity is local to the receiver connection and missing counters remain unknown', () => {
  const row = {
    stats: {
      case: 'mediaPlayout',
      value: {
        rtc: { id: 'device', timestamp: 1n },
        audioPlayout: { kind: 'audio', totalPlayoutDelay: 0 },
      },
    },
  };
  const stats = new TransportStats();
  const result = stats.snapshot({ publisherStats: [row], subscriberStats: [row] }, 100);
  assert.notEqual(result[0].playout, result[1].playout);
  assert.equal(result[0].playoutMeanMs, undefined);
  assert.equal('totalSamplesCount' in result[0], false);
});
