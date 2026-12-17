"use strict";
const $ = (id) => document.getElementById(id);
const fps = 25,
  ink = "#256454";
let cfg,
  active,
  promptTab = true,
  job,
  phase,
  samples = [],
  statusData = {},
  list = [];
let position = 0,
  speed = 1,
  playing = false,
  buffering = false,
  epoch,
  source,
  muted = false,
  lastTick = -1;
const ctx = new AudioContext({ sampleRate: 48000 }),
  gain = ctx.createGain();
gain.connect(ctx.destination);
const voices = new Map(),
  loading = new Map();
const seconds = (i) => (i / fps).toFixed(2);
const ms = (v) => (v == null ? "—" : Math.round(v) + " ms");
const name = (run) => cfg.models[run.mode][0];
const cut = () => ($("interrupt").checked ? +$("cut").value : 0);
const count = (run) => run?.frames?.length || 0;
const limit = () => count(active);
const ready = (run) => count(run) === cfg.ticks;
const mean = (run) =>
  run?.blocks.length ? run.blocks.reduce((s, b) => s + b.ms, 0) / run.blocks.length : null;
const icon = (path) =>
  '<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24">' + path + "</svg>";
function buttons() {
  $("play").disabled = !limit();
  $("play").innerHTML = icon(
    playing || buffering
      ? '<path fill="currentColor" d="M5 4h5v16H5zm9 0h5v16h-5z"/>'
      : '<path fill="currentColor" d="M6 3l15 9-15 9z"/>',
  );
  $("play").ariaLabel = playing || buffering ? "Pause" : "Play";
  $("sound").innerHTML = icon(
    '<g stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"><path d="M3 9h4l5-4v14l-5-4H3z"/><path d="' +
      (muted ? "M16 9l6 6m0-6-6 6" : "M16 8q4 4 0 8m3-11q7 7 0 14") +
      '"/></g>',
  );
  $("sound").ariaLabel = muted ? "Unmute" : "Mute";
  $("render").disabled = !!job || phase !== "Ready";
  $("render").textContent = job ? "Generating…" : "Generate clip";
  $("clipTab").disabled = $("promptTab").disabled = !!job || !!pending;
  $("model").disabled = !!job || !!pending;
  const fixed = fixedReply();
  $("fixedReply").disabled = $("startMs").disabled = !!pending;
  $("question").disabled = !!pending || fixed;
  $("generate").disabled = !pending && (phase !== "Ready" || (!fixed && !$("question").value.trim()));
  $("generate").textContent = pending ? "Cancel" : fixed ? "Run fixed reply" : "Generate reply";
  $("interrupt").disabled = !!job;
  $("cut").disabled = !!job || !cut();
  $("export").disabled = !active?.done;
  $("jump").hidden = !active?.cut;
  $("jump").disabled = !active?.cut || limit() <= active.cut;
  $("scrub").disabled = !limit();
}
function issue(e) {
  $("alert").hidden = !e;
  $("alert").textContent = e?.message || e || "";
}
async function get(url, post = false) {
  const res = await fetch(url, post ? { method: "POST", headers: { "X-Playground": "1" } } : {});
  if (!res.ok) throw new Error((await res.json()).detail || "Request failed");
  return res.json();
}
function audio(c) {
  if (voices.size >= 10 && !voices.has(c)) voices.delete(voices.keys().next().value);
  if (!voices.has(c))
    voices.set(
      c,
      fetch("/audio/" + c)
        .then((r) => r.arrayBuffer())
        .then((b) => ctx.decodeAudioData(b))
        .catch((e) => {
          voices.delete(c);
          throw e;
        }),
    );
  return voices.get(c);
}
function packetReader(res) {
  const reader = res.body.getReader();
  let tail = new Uint8Array();
  async function read(n) {
    const out = new Uint8Array(n);
    for (let k = 0; k < n; ) {
      if (!tail.length) {
        const { done, value } = await reader.read();
        if (done) throw Error("Transfer interrupted. Check the SSH tunnel.");
        tail = value;
      }
      const len = Math.min(tail.length, n - k);
      out.set(tail.subarray(0, len), k);
      k += len;
      tail = tail.subarray(len);
    }
    return out;
  }

  return read;
}
async function receive(r, live) {
  // Read exactly n bytes regardless of the HTTP transport's packet boundaries.
  const voice = audio(r.cut);
  voice.catch(() => {});
  const res = await fetch("/stream/" + r.id);
  if (!res.ok) throw Error("Replay unavailable. Generate the clip again.");
  const read = packetReader(res);
  r.frames = [];
  for (let i = 0; i < cfg.blocks; i++) {
    const size = new DataView((await read(4)).buffer).getUint32(0);
    const meta = JSON.parse(new TextDecoder().decode(await read(size)));
    if (meta.error) throw Error(meta.error);
    if (live) {
      r.blocks.push(meta.block);
      r.summary = meta.summary;
      if (r === active) metrics();
    }
    const data = await read(meta.size),
      view = new DataView(data.buffer);
    let off = 0;
    for (let k = 0; k < cfg.block; k++) {
      const n = view.getUint32(off);
      off += 4;
      r.frames.push(new Blob([data.subarray(off, off + n)], { type: "image/jpeg" }));
      off += n;
    }
    if (off !== data.length) throw Error("Invalid frame packet");
    r.voice = await voice;
    if (r === active) {
      if (live && i === 0) {
        await paint(r, 0, "frame");
        r.wait = performance.now() - r.start;
        if (ctx.state === "running") play();
      }
      refresh();
      if (buffering && limit() > position + 1) play();
    }
  }
  r.done = true;
}
function load(r, live = false) {
  if (ready(r)) return Promise.resolve();
  if (!loading.has(r.id))
    loading.set(
      r.id,
      receive(r, live).finally(() => loading.delete(r.id)),
    );
  return loading.get(r.id);
}
async function paint(r, t, id) {
  const canvas = $(id),
    blob = r?.frames?.[t];
  if (!blob) return;
  const image = await createImageBitmap(blob);
  if (!promptTab && r === active && (!playing || Math.abs(t - position) < 4))
    canvas.getContext("2d").drawImage(image, 0, 0);
  image.close();
}
function stop() {
  if (source) {
    source.stop();
    source.disconnect();
    source = null;
  }
  playing = false;
  buffering = false;
  buttons();
}
function play() {
  if (promptTab || !active?.voice || !limit()) return;
  stop();
  if (position >= cfg.ticks) position = 0;
  if (position >= limit()) {
    buffering = true;
    buttons();
    return;
  }
  source = ctx.createBufferSource();
  source.buffer = active.voice;
  source.playbackRate.value = speed;
  source.connect(gain);
  epoch = ctx.currentTime - position / fps / speed;
  source.start(0, position / fps);
  playing = true;
  buttons();
}
function toggle() {
  ctx.resume();
  if (playing || buffering) stop();
  else play();
}
function tick() {
  if (playing) {
    position = Math.min((ctx.currentTime - epoch) * fps * speed, limit());
    if (position >= limit()) {
      stop();
      buffering = position < cfg.ticks;
      buttons();
      progress();
    }
    if (Math.floor(position) !== lastTick) updateFrame();
  }
  requestAnimationFrame(tick);
}
function updateFrame() {
  const t = Math.max(0, Math.min(limit() - 1, Math.floor(position)));
  lastTick = Math.floor(position);
  $("time").textContent = seconds(position) + " / " + seconds(cfg.ticks) + " s";
  $("scrub").value = position;
  paint(active, t, "frame");

  plotClip(t);
}
function progress() {
  let msg = "Same portrait and voice for every model";
  if (active) {
    if (active.error) msg = "Render failed";
    else if (!ready(active))
      msg =
        (job ? "Generating" : "Loading") + " · " + count(active) + " / " + cfg.ticks + " frames";
    else
      msg = active.cut
        ? "Silence from " + seconds(active.cut) + " to " + seconds(active.resume) + " s"
        : "Uninterrupted speech sample";
    if (buffering) msg = "Buffering · " + msg;
  }
  $("progress").textContent = msg;
}
function metrics() {
  plotClip(Math.floor(position));
}
function refresh() {
  if (promptTab) {
    buttons();
    plotMovie();
    return;
  }
  buttons();
  progress();
  metrics();
  updateFrame();
}
function controls() {
  $("when").value = cut() ? seconds(cut()) + " s" : "Off";
  $("description").textContent =
    !cut() && $("model").value === "stop"
      ? "Quiet stop requires an interruption. Without a cut, it runs the two-step baseline."
      : cfg.models[$("model").value][1];
}
async function selectRun(r, live = false) {
  const previous = active;
  const preserve = previous && r && r.cut === previous.cut && !live && position < cfg.ticks;
  const keepPlaying = preserve && playing;
  stop();
  issue(null);
  active = r;

  position = preserve ? position : 0;
  $("frame").getContext("2d").clearRect(0, 0, 512, 384);
  if (r) {
    $("model").value = r.mode;
    $("interrupt").checked = !!r.cut;
    if (r.cut) $("cut").value = r.cut;
  }
  controls();

  refresh();
  $("title").textContent = cfg.models[$("model").value][0];
  if (!r) return;
  try {
    await load(r, live);
    if (active === r) {
      if (!promptTab && keepPlaying && !playing && position < cfg.ticks) play();
      refresh();
    }
  } catch (e) {
    if (active === r) {
      stop();
      r.error = String(e);
      issue(e);
    }
    if (live) throw e;
  }
}
function choose() {
  const match = list.find((r) => r.mode === $("model").value && r.cut === cut());
  selectRun(match);
}
async function generate() {
  if (job) return;
  const mode = $("model").value,
    c = cut();
  ctx.resume();
  stop();
  job = true;
  buttons();
  issue(null);
  try {
    const start = performance.now();
    const { id } = await get("/run/" + mode + "/" + c, true);
    const r = {
      id,
      mode,
      cut: c,
      resume: c ? (Math.floor(c / 32) + 2) * 32 : null,
      start,
      blocks: [],
    };
    await selectRun(r, true);
    list = [r, ...list.filter((o) => o.mode !== mode || o.cut !== c)].slice(0, 18);
  } catch (e) {
    issue(e);
  } finally {
    job = false;
    refresh();
  }
}
// Clip plots use native model time. Resource plots use wall time.
function chart(id, curves, max, options = {}) {
  const canvas = $(id),
    w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpr = window.devicePixelRatio || 1;
  if (!w || !h) return;
  const c = canvas.getContext("2d");
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  const left = options.axis ? 34 : 0,
    top = 7,
    base = h - (options.axis ? 16 : 2);
  const x = (i) => left + ((w - left - 5) * i) / options.n,
    y = (v) => base - ((base - top) * v) / max;
  c.font = "10px system-ui";
  c.fillStyle = "#68716e";
  c.lineWidth = 1;
  if (options.speech) {
    c.fillStyle = "#cee2d9";
    options.speech.forEach((talk, i) => {
      c.fillStyle = options.cancelled[i] ? "#f1c987" : "#cee2d9";
      if (talk) c.fillRect(x(i), top, x(i + 1) - x(i) + 0.5, base - top);
    });
  }
  for (const v of [0, max / 2, max]) {
    c.strokeStyle = "#e3e8e6";
    c.beginPath();
    c.moveTo(left, y(v));
    c.lineTo(w - 5, y(v));
    c.stroke();
    c.fillStyle = "#69706d";
    c.textAlign = "right";
    if (options.axis) c.fillText(String(+v.toFixed(2)), left - 5, y(v) + 3);
  }
  if (options.axis) {
    c.textAlign = "center";
    for (let i = 0; i * fps < options.n - 5; i += Math.max(1, Math.ceil(options.n / fps / 5)))
      c.fillText(i + "s", x(i * fps), h - 2);
  }
  if (options.mark) {
    c.setLineDash([4, 3]);
    c.strokeStyle = "#858e89";
    c.beginPath();
    options.mark.forEach((budget, i) => {
      if (i === 0) c.moveTo(left, y(budget));
      if (i > 0 && options.mark[i - 1] !== budget) c.lineTo(x(i), y(budget));
      c.lineTo(x(i + 1), y(budget));
    });
    c.stroke();
    c.setLineDash([]);
  }
  for (const [values, color] of curves) {
    if (!values?.length) continue;
    c.lineWidth = 1.85;
    c.strokeStyle = color;
    c.lineJoin = "round";
    c.beginPath();
    let fresh = true;
    values.forEach((v, i) => {
      if (v == null) {
        fresh = true;
        return;
      }
      if (fresh) c.moveTo(x(i), y(v));
      else c.lineTo(x(i), y(v));
      fresh = false;
    });
    c.stroke();
    if (!options.axis) {
      c.lineTo(x(values.length - 1), base);
      c.lineTo(x(0), base);
      c.closePath();
      c.fillStyle = "#28675410";
      c.fill();
    }
  }
  if (options.axis && options.at != null) {
    c.strokeStyle = "#354740";
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(x(options.at), top);
    c.lineTo(x(options.at), base);
    c.stroke();
  }
}
function plotClip(t) {
  if (!promptTab) drawMetrics(active, t);
}
function drawMetrics(run, t) {
  const blocks = run?.blocks || [],
    motion = blocks.flatMap((b) => b.motion),
    speech = blocks.flatMap((b) => b.speech);
  const cancelled = blocks.flatMap((b) =>
    b.speech.map((v, i) => v && i >= (b.muteFrom ?? Infinity)),
  );
  $("mutedKey").hidden = !cancelled.some(Boolean);
  const latency = blocks.flatMap((b) => Array(b.motion.length).fill(b.ms));
  const budget = blocks.flatMap((b) => Array(b.motion.length).fill((b.frames || cfg.block) * 40));
  const opts = { axis: true, n: run?.ticks || cfg.ticks, at: blocks.length ? t : null };
  $("gap").textContent = motion[t] != null ? motion[t].toFixed(2) + "%" : "—";
  chart("mouth", [[motion, ink]], Math.max(2, Math.ceil(Math.max(0, ...motion))), {
    ...opts,
    speech,
    cancelled,
  });
  chart(
    "timing",
    [[latency, ink]],
    Math.max(1600, Math.ceil(Math.max(0, ...latency) / 400) * 400),
    { ...opts, mark: budget },
  );
  const frames = budget[t] / 40;
  $("latency").textContent = blocks.length
    ? promptTab
      ? ms(latency[t]) + " / " + frames + " frames"
      : ms(mean(run)) + " / block"
    : "—";
  $("first").textContent = promptTab
    ? "VM stalls " + ms(run?.gapsMs)
    : run?.wait
      ? "First frame " + ms(run.wait)
      : "First block " + ms(blocks[0]?.ready);
}
function resources() {
  const s = samples.at(-1);
  if (!s) return;
  $("gpu").textContent = s.gpu + "%";
  $("vram").textContent = s.vram.toFixed(1) + " / " + statusData.capacity + " GiB";
  $("cpu").textContent = "CPU " + s.cpu + "%";
  $("ram").textContent = "RAM " + s.ram + " / " + statusData.host_ram + " GiB";
  $("gpuName").textContent = statusData.gpu;
  chart("gpuGraph", [[samples.map((v) => v.gpu), ink]], 100, { n: 79 });
  chart("memoryGraph", [[samples.map((v) => v.vram), ink]], statusData.capacity, { n: 79 });
}
async function poll() {
  try {
    statusData = await get("/status");
    samples = statusData.samples;
    phase = statusData.phase;
    if (statusData.error) issue(statusData.error);
    if (pending && phase !== "Ready") $("stageMessage").textContent = phase + "…";
    resources();
  } catch (e) {
    phase = "Disconnected";
  }
  $("phase").textContent = phase;
  $("dot").className = phase === "Ready" ? "ok" : phase === "Rendering" ? "busy" : "";
  buttons();
  setTimeout(poll, job ? 250 : 950);
}
function save() {
  const rows = [
    "model,tick,time_ms,in_cut,lip_gap_ratio,frame_change_pct,speech,frame_luma,block,block_ms,block_ready_ms,gpu_pct,vram_gib,cpu_pct,ram_gib",
  ];
  const r = active;
  r.blocks.forEach((b, i) =>
    b.gaps.forEach((v, j) => {
      const t = cfg.block * i + j,
        s = b.resources;
      rows.push(
        [
          r.mode,
          t,
          t * 40,
          +(!!r.cut && t >= r.cut && t < r.resume),
          v,
          b.motion[j],
          +b.speech[j],
          b.luma[j],
          i,
          b.ms,
          b.ready,
          s?.gpu,
          s?.vram,
          s?.cpu,
          s?.ram,
        ].join(","),
      );
    }),
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\n")], { type: "text/csv" }));
  a.download = "chert-" + active.mode + "-" + active.cut + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 500);
}
async function init() {
  $("help").onclick = () => $("details").showModal();

  cfg = await get("/config");
  for (const [id, [label]] of Object.entries(cfg.models)) $("model").add(new Option(label, id));
  $("cut").value = cfg.defaultCut;
  $("scrub").max = cfg.ticks;
  $("model").onchange = () => (promptTab ? updateSource() : choose());
  $("promptTab").onclick = () => !promptTab && switchTab(true);
  $("clipTab").onclick = () => promptTab && switchTab(false);
  initPrompt();
  $("cut").oninput = controls;
  $("cut").onchange = choose;
  $("interrupt").onchange = choose;
  $("render").onclick = generate;
  $("export").onclick = save;
  $("jump").onclick = () => {
    ctx.resume();
    stop();
    position = Math.max(0, active.cut - 14);
    updateFrame();
    play();
  };
  $("play").onclick = toggle;
  $("sound").onclick = () => {
    muted = !muted;
    gain.gain.value = muted ? 0 : 1;
    buttons();
  };
  $("speed").onclick = () => {
    const resume = playing;
    stop();
    speed = speed === 1 ? 0.5 : 1;
    $("speed").textContent = speed + "×";
    if (resume) play();
  };
  $("scrub").oninput = () => {
    stop();
    position = Math.min(+$("scrub").value, limit());
    updateFrame();
  };
  window.addEventListener("resize", () => {
    refresh();
    resources();
  });
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target === document.body && limit() && !$("details").open) {
      e.preventDefault();
      toggle();
    }
  });
  switchTab(true);
  poll();
  tick();
}
async function switchTab(live) {
  $("movie").pause();
  stop();
  active = null;
  promptTab = live;
  issue(null);
  $("promptTab").setAttribute("aria-pressed", live);
  $("clipTab").setAttribute("aria-pressed", !live);
  $("promptPanel").hidden = $("breakdown").hidden = !live;
  $("frame").hidden = live;
  $("movie").hidden = !live || !result;
  $("title").hidden = live && !!result;
  for (const id of ["replay", "tests", "description"]) $(id).hidden = live;
  const prior = $("model").querySelector('[value="prior"]');
  prior.hidden = prior.disabled = live;
  for (const name of cfg.promptOnly ?? []) {
    const choice = $("model").querySelector(`[value="${name}"]`);
    choice.hidden = choice.disabled = !live;
  }
  if ($("model").selectedOptions[0]?.disabled) $("model").value = "two";
  $("frame").getContext("2d").clearRect(0, 0, 512, 384);
  if (live) {
    updateSource();
    refresh();
  }
  if (!live) {
    controls();
    try {
      const recent = await get("/recent");
      if (promptTab || job || active) return;
      const previous = list;
      list = recent.reverse().map((r) => previous.find((o) => o.id === r.id) || r);
      choose();
    } catch (e) {
      if (!promptTab) issue(e);
    }
  }
}
window.addEventListener("DOMContentLoaded", () => init().catch(issue));
