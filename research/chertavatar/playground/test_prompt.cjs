// Run with node --test test_prompt.cjs. No browser or voice service required.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

function element() {
  return {
    style: {},
    children: [],
    append(...nodes) {
      this.children.push(...nodes);
    },
    replaceChildren() {
      this.children = [];
    },
  };
}
const nodes = {};
const player = {
  document: { createElement: element },
  $: (id) => (nodes[id] ??= element()),
  ms: (n) => Math.round(n) + " ms",
};
vm.runInNewContext(readFileSync(join(__dirname, "web/prompt.js"), "utf8"), player);

test("prompt and reply are in seconds on the MP4 timeline", () => {
  player.drawBreakdown({
    promptMs: 1480,
    replyMs: 4920,
    delayMs: 3440,
    timing: { voice: 966, wait: 700, render: 594, vm: 54, play: 1126 },
  });
  assert.equal(nodes.timingNote.textContent, "Prompt ends at 1.48 s · Reply starts at 4.92 s");
  assert.equal(nodes.roundTotal.textContent, "3440 ms");
});

test("the timing bar distinguishes arrived context, compute and both waits", () => {
  player.drawBreakdown({
    promptMs: 2000,
    replyMs: 5010,
    delayMs: 3010,
    timing: { voice: 1270, wait: 900, render: 520, vm: 50, play: 270 },
    stages: {
      voice: 1270,
      context: 800,
      slot: 100,
      render: 520,
      overhead: 30,
      hold: 20,
      queue: 190,
      leading: 80,
    },
  });
  const bars = nodes.segments.children;
  assert.equal(bars.length, 8);
  assert.match(bars[1].title, /Collect audio 800 ms/);
  assert.match(bars[2].title, /Wait for renderer 100 ms/);
  assert.match(bars[5].title, /Hold before send 20 ms/);
  assert.match(bars[7].title, /Leading silence 80 ms/);
  assert.ok(Math.abs(bars.reduce((n, b) => n + parseFloat(b.style.width), 0) - 100) < 1e-6);
  player.drawBreakdown(null);
  assert.equal(nodes.segments.children.length, 0);
});

test("graphs exclude unplayed frames and account for a 200 ms stall", () => {
  const last = { start: 25, at: 28800, motion: Array(32), speech: Array(32) };
  const run = { blocks: [last], ticks: 57 };
  player.trimToPlayback(run, 1.6);
  assert.equal(run.ticks, 35);
  assert.equal(last.motion.length, 10);
  assert.equal(last.speech.length, 10);
});
