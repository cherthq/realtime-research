"use strict";
let pending = null,
  result = null;

const stages = [
  ["voice", "Voice model response", "#1766c2"],
  ["wait", "Audio context wait", "#e69f00"],
  ["render", "Avatar render", "#00865d"],
  ["vm", "VM overhead", "#e04636"],
  ["play", "Playback queue wait", "#803db4"],
];

const measuredStages = [
  ["voice", "Voice model response", "#1766c2"],
  ["context", "Collect audio", "#d08d00"],
  ["slot", "Wait for renderer", "#a9571a"],
  ["render", "Avatar render", "#00865d"],
  ["overhead", "Dispatch and encode", "#dd5246"],
  ["hold", "Hold before send", "#876a47"],
  ["queue", "Playback queue", "#803db4"],
  ["leading", "Leading silence", "#596776"],
];

function drawBreakdown(r) {
  const timing = r?.stages ?? r?.timing;
  const bar = $("segments"),
    key = $("timingKey");
  bar.replaceChildren();
  key.replaceChildren();
  const delay = r?.fixture ? r.delayMs - r.timing.voice : r?.delayMs;
  $("roundTotal").textContent = ms(delay);
  $("timingNote").textContent = !r
    ? "End of prompt to first audible reply"
    : r.fixture
      ? `Audio arrives at ${((r.promptMs + r.timing.voice) / 1000).toFixed(2)} s · Reply starts at ${(r.replyMs / 1000).toFixed(2)} s`
      : !timing
        ? "The response began before the prompt ended. Stages overlap."
        : `Prompt ends at ${(r.promptMs / 1000).toFixed(2)} s · Reply starts at ${(r.replyMs / 1000).toFixed(2)} s`;
  for (const [id, label, color] of r?.stages ? measuredStages : stages) {
    if (r?.fixture && id === "voice") continue;
    const item = document.createElement("span"),
      dot = document.createElement("i");
    dot.style.background = color;
    const value = document.createElement("b");
    value.textContent = "—";
    if (timing && delay > 0) {
      const duration = Math.max(0, timing[id]),
        pct = (100 * duration) / delay;
      const seg = document.createElement("span");
      seg.style.width = pct + "%";
      seg.style.background = color;
      value.textContent =
        ms(duration) + " · " + (pct > 0 && pct < 1 ? "<1" : Math.round(pct)) + "%";
      seg.title = label + " " + value.textContent;
      bar.append(seg);
    }
    item.append(dot, label, value);
    key.append(item);
  }
}

function promptTitle() {
  $("title").hidden = promptTab && !!result;
  if (promptTab) $("title").textContent = pending ? "Generating…" : cfg.models[$("model").value][0];
}

function plotMovie() {
  if (!promptTab) return;
  const sample = $("movie").currentTime * 24000;
  const b = result?.blocks.findLast((block) => block.at <= sample);
  const tick = b ? b.start + Math.min(b.motion.length - 1, Math.floor((sample - b.at) / 960)) : 0;
  drawMetrics(result, tick);
}

function clearMovie() {
  const v = $("movie");
  v.pause();
  v.removeAttribute("src");
  v.load();
  if (result) URL.revokeObjectURL(result.url);
  result = null;
  $("saveMovie").removeAttribute("href");
  $("movieTools").hidden = v.hidden = $("captions").hidden = true;
  $("stageMessage").textContent = $("heard").textContent = $("answer").textContent = "";
  drawBreakdown(null);
  promptTitle();
  plotMovie();
}

// The VM can finish partway through the last rendered block.
function trimToPlayback(run, duration) {
  const last = run.blocks.at(-1);
  if (!last || !Number.isFinite(duration)) return;
  const frames = Math.max(0, Math.ceil((Math.round(duration * 24000) - last.at) / 960));
  last.motion = last.motion.slice(0, frames);
  last.speech = last.speech.slice(0, frames);
  run.ticks = last.start + last.motion.length;
}

function deadlineNote(blocks) {
  const decision = blocks.find((b) => b.deferredIdle);
  if (!decision) return "";
  return decision.speechSamples
    ? "Waited for audio and started speech at the next block boundary."
    : "Waited for audio, then rendered another listening block to avoid a stall.";
}

function readyMovie(meta, blob, mode) {
  clearMovie();
  result = {
    ...meta,
    mode,
    url: URL.createObjectURL(blob),
    ticks: meta.blocks.reduce((sum, b) => sum + b.motion.length, 0),
  };
  const video = $("movie");
  video.src = result.url;
  video.hidden = $("movieTools").hidden = false;
  $("clipName").textContent = cfg.models[mode][0] + (meta.fixture ? " · Fixed" : "");
  $("jumpReply").textContent = meta.fixture ? "Audio arrival" : "End of prompt";
  $("saveMovie").href = result.url;
  $("saveMovie").download = "chert-" + mode + "-" + Date.now() + ".mp4";
  $("heard").textContent = meta.captions.user || "—";
  $("answer").textContent = meta.captions.assistant || "—";
  $("captions").hidden = !meta.captions.user && !meta.captions.assistant;
  $("stageMessage").textContent = meta.truncated
    ? "Replay limited to 45 seconds after the prompt."
    : deadlineNote(meta.blocks);
  promptTitle();
  drawBreakdown(result);
  plotMovie();
}

function cancelPrompt() {
  const socket = pending;
  pending = null;
  socket?.close();
  $("stageMessage").textContent = "";
  buttons();
  promptTitle();
}
function generatePrompt(event) {
  event.preventDefault();
  if (pending) return cancelPrompt();
  const text = $("question").value.trim(),
    mode = $("model").value;
  const fixed = fixedReply();
  if ((!text && !fixed) || phase !== "Ready" || !promptTab) return;
  const request = fixed
    ? { provider: "fixture", startMs: +$("startMs").value }
    : { text, provider: cfg.provider };
  issue(null);
  $("movie").pause();
  const socket = (pending = new WebSocket(`ws://${location.host}/prompt/${mode}`));
  $("stageMessage").textContent = "Preparing prompt…";
  buttons();
  promptTitle();
  let meta;
  socket.onopen = () => {
    if (pending === socket) socket.send(JSON.stringify(request));
  };
  socket.onmessage = ({ data }) => {
    if (pending !== socket) return;
    if (typeof data === "string") {
      meta = JSON.parse(data);
      $("stageMessage").textContent = "Downloading replay…";
      return;
    }
    pending = null;
    readyMovie(meta, new Blob([data], { type: "video/mp4" }), mode);
    buttons();
  };
  socket.onclose = (e) => {
    if (pending !== socket) return;
    pending = null;
    $("stageMessage").textContent = "";
    issue(e.reason || "Replay interrupted. Check the connection and try again.");
    buttons();
    promptTitle();
  };
}
function fixedReply() {
  return $("fixedReply").checked;
}

function updateSource() {
  const fixed = fixedReply();
  $("inputLabel").textContent = fixed ? "Audio arrival after" : "Prompt";
  $("inputLabel").htmlFor = fixed ? "startMs" : "question";
  $("startMs").hidden = !fixed;
  $("question").hidden = fixed;
  $("tip").textContent = fixed
    ? "Same six-second clip, streamed in real time. No API call."
    : cfg.provider === "gpt-live"
      ? "Piper reads your prompt to GPT-Live. OpenAI usage charges apply."
      : "Piper reads your prompt to the local voice model.";
  buttons();
  promptTitle();
}

function initPrompt() {
  $("fixedReply").onchange = updateSource;
  $("question").oninput = buttons;
  $("questionForm").onsubmit = generatePrompt;
  $("clearMovie").onclick = clearMovie;
  const video = $("movie");
  $("jumpReply").onclick = () => {
    video.currentTime = (result.promptMs + (result.fixture ? result.timing.voice : 0)) / 1000;
  };
  video.onloadedmetadata = () => {
    if (result && video.currentSrc === result.url) trimToPlayback(result, video.duration);
  };
  video.onseeked = video.onloadeddata = video.onended = video.onpause = plotMovie;
  let frame;
  video.onplay = () => {
    cancelAnimationFrame(frame);
    function draw() {
      plotMovie();
      if (!video.paused) frame = requestAnimationFrame(draw);
    }
    draw();
  };
  video.onerror = () => {
    if (result) issue("Browser playback failed. Save the MP4 to view it locally.");
  };
  window.addEventListener("pagehide", () => pending?.close());
  drawBreakdown(null);
}
