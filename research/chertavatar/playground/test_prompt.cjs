// Run with node --test test_prompt.cjs. No browser or voice service required.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

function element() {
  return { style: {}, append() {}, replaceChildren() {} };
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

test("graphs exclude unplayed frames and account for a 200 ms stall", () => {
  const last = { start: 25, at: 28800, motion: Array(32), speech: Array(32) };
  const run = { blocks: [last], ticks: 57 };
  player.trimToPlayback(run, 1.6);
  assert.equal(run.ticks, 35);
  assert.equal(last.motion.length, 10);
  assert.equal(last.speech.length, 10);
});

test("deadline replay distinguishes a wait, a fallback and no intervention", () => {
  assert.match(player.deadlineNote([{deferredIdle: true, speechSamples: 61440}]), /started speech/);
  assert.match(player.deadlineNote([{deferredIdle: true, speechSamples: 0}]), /listening block/);
  assert.equal(player.deadlineNote([{ deferredIdle: false }]), "");
});

test("fixed audio survives a model switch", () => {
  player.$("fixedReply").checked = true;
  for (const model of ["two", "four", "stop", "strict", "temporary", "anchor"]) {
    player.$("model").value = model;
    assert.equal(player.fixedReply(), true);
  }
  player.$("model").value = "two";
});
