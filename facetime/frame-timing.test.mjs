import test from 'node:test';
import assert from 'node:assert/strict';
import { forwardedTiming } from './frame-timing.mjs';

test('preserve explicit frame association without mistaking receiver timestamp for capture time', () => {
  assert.deepEqual(
    forwardedTiming({
      frameId: 131073,
      userTimestamp: 1796300000000000n,
      timestampUs: 5000n,
      userData: 'PRIVATE',
    }),
    { frameId: 131073, userTimestamp: 1796300000000000n },
  );
  assert.deepEqual(forwardedTiming({ frameId: 131073, timestampUs: 5000n }), { frameId: 131073 });
});

test('default, corrupt and overflowing timing fields cannot become valid metadata', () => {
  for (const frameId of [undefined, 0, -1, 1.1, NaN, 2 ** 32, '123'])
    assert.deepEqual(forwardedTiming({ frameId }), {});
  for (const userTimestamp of [0n, -1n, 2n ** 64n, 123, NaN])
    assert.deepEqual(forwardedTiming({ userTimestamp }), {});
  assert.deepEqual(forwardedTiming(null), {});
  assert.deepEqual(forwardedTiming({ frameId: 0xffffffff, userTimestamp: 0xffffffffffffffffn }), {
    frameId: 0xffffffff,
    userTimestamp: 0xffffffffffffffffn,
  });
});
