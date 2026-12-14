// Run with node --test test_playback.cjs. No GPU, microphone or API access.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const player = { window: {}, $: () => ({ getContext() {} }) };
vm.runInNewContext(readFileSync(join(__dirname, "web/live.js"), "utf8"), player);

function replay(buffered, arrivals) {
  const s = { buffered, holds: 0, gapSeconds: 0, skipped: 0 };
  const starts = arrivals.map((ms, i) => player.scheduleBlock(s, ms / 1000, i ? 1.28 : 1));
  return { ...s, starts: starts.map((v) => Math.round(v * 1000)) };
}

test("direct playback has no startup or restart delay and keeps early frames in order", () => {
  const s = replay(false, [200, 800, 2700, 3000]);
  assert.deepEqual(s.starts, [200, 1200, 2700, 3980]);
  assert.equal(s.holds, 1);
  assert.equal(Math.round(s.gapSeconds * 1000), 220);
  assert.match(player.playbackStats(s, 4.1), /1 stall · 220 ms stalled/);
});

test("the optional 480 ms reserve absorbs the same late arrival", () => {
  const s = replay(true, [200, 800, 2700, 3000]);
  assert.deepEqual(s.starts, [680, 1680, 2960, 4240]);
  assert.equal(s.holds, 0);
});

test("multiple late blocks expose every gap even between screen refreshes", () => {
  const s = replay(false, [0, 1010, 2299]);
  assert.deepEqual(s.starts, [0, 1010, 2299]);
  assert.equal(s.holds, 2);
  assert.equal(Math.round(s.gapSeconds * 1000), 19);
  assert.match(player.playbackStats(s, 3.679), /3 stalls · 119 ms stalled/);
});
