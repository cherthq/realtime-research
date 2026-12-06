import test from 'node:test';
import assert from 'node:assert/strict';
import { markerPair, playMarkerFixture } from './phone-marker-fixture.mjs';

test('one-minute fixture uses nineteen matching binary/tone markers below 2.4 kHz', async () => {
  const ids = [],
    count = { audio: 0, video: 0 };
  const result = await playMarkerFixture(
    {
      push: async (pair, index) => {
        count.audio += pair.pcm.length;
        count.video++;
        if (!pair.id) return;
        let decoded = 0;
        for (let bit = 0; bit < 8; bit++)
          if (pair.rgb[(24 * 512 + 24 + bit * 28) * 3] > 200) decoded |= 1 << bit;
        assert.equal(decoded, pair.id);
        // Frequency and phase stay continuous across the eight native flash frames.
        for (const n of [0, 77, 1900])
          assert.equal(
            pair.pcm[n],
            Math.trunc(
              5000 * Math.sin((2 * Math.PI * (400 + pair.id * 100) * (index * 1920 + n)) / 48000),
            ) | 0,
          );
      },
    },
    { onMarker: (mark) => ids.push(mark.id) },
  );
  assert.deepEqual(
    ids,
    Array.from({ length: 19 }, (_, i) => i + 1),
  );
  assert.equal(result.expected_markers, 19);
  assert.equal(count.audio, 60 * 48000);
  assert.equal(count.video, 60 * 25); // Publisher performs 25 -> 24 decimation.
});

test('cancel stops without sending another pair and invalid durations fail closed', async () => {
  const abort = new AbortController();
  let count = 0;
  await assert.rejects(
    playMarkerFixture(
      {
        push: async () => {
          count++;
          abort.abort();
        },
      },
      { signal: abort.signal },
    ),
    { name: 'AbortError' },
  );
  assert.equal(count, 1);
  await assert.rejects(playMarkerFixture({}, { seconds: 300 }), /20–90/);
  assert.throws(() => markerPair(90 * 25), /Invalid/);
});
