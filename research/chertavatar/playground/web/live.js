"use strict";
let session, lastReply, worklet, review;
const codec = { codec: "avc1.42C01E", codedWidth: 512, codedHeight: 384, optimizeForLatency: true };
const canDecode = window.VideoDecoder
  ? VideoDecoder.isConfigSupported(codec)
      .then((r) => r.supported)
      .catch(() => false)
  : Promise.resolve(false);
function voiceTip() {
  $("tip").textContent = cfg.provider === "gpt-live"
    ? "GPT-Live 1.1 · Marin · Mic audio goes to OpenAI. Usage charges may apply."
    : "Local voice · Allow microphone access, then speak naturally. Headphones work best.";
}
const avatarCanvas = $("frame").getContext("2d");

function resetView() {
  review = null;
  $("review").hidden = true;
  $("delivery").hidden = true;
  avatarCanvas.clearRect(0, 0, 512, 384);
  lastReply = null;
  state(cfg.models[$("model").value][0]);
  refresh();
}
function state(message) {
  $("title").textContent = session?.muted && message === "Listening" ? "Mic muted" : message;
}
function changeLiveModel() {
  if (!session) {
    resetView();
    return;
  }
  send(session, { mode: $("model").value });
}
function send(s, message) {
  if (session === s && s.socket?.readyState === WebSocket.OPEN)
    s.socket.send(JSON.stringify(message));
}
function initCall() {
  voiceTip();
  $("reviewTick").oninput = reviewFrame;
  $("clearReview").onclick = resetView;
  $("call").onclick = () => (session ? endCall() : startCall());
  $("mute").onclick = () => {
    const s = session;
    if (!s?.stream) return;
    s.muted = !s.muted;
    for (const track of s.stream.getAudioTracks()) track.enabled = !s.muted;
    s.speaking = false;
    s.loud = 0;
    s.audio = [];
    send(s, { mic: s.muted ? "mute" : "unmute" });
    $("mute").textContent = s.muted ? "Unmute mic" : "Mute mic";
    if (!s.talking) state("Listening");
  };
  window.addEventListener("pagehide", endCall);
}
function release(item) {
  item.player.stop();
  item.player.disconnect();
  item.frames.forEach((f) => f.close());
}
function endCall() {
  const s = session;
  session = null;
  if (s) {
    clearInterval(s.clock);
    s.socket?.close();
    s.queue.forEach(release);
    s.stream?.getTracks().forEach((t) => t.stop());
    s.input?.disconnect();
    s.node?.disconnect();
    if (s.node) s.node.port.onmessage = null;
    s.queue = [];
    resetView();
    if (s.blocks.length) {
      review = { blocks: s.blocks, wait: s.wait, ticks: cfg.ticks };
      $("review").hidden = false;
      $("delivery").hidden = false;
      $("delivery").textContent = playbackStats(s, ctx.currentTime);
      $("reviewTick").max = s.blocks.reduce((n, b) => n + b.motion.length, 0) - 1;
      $("reviewTick").value = s.tick;
      reviewFrame();
    }
  }
  $("buffered").disabled = false;
  $("call").classList.remove("on");
  $("callText").textContent = "Start conversation";
  $("call").querySelector("path").setAttribute("d", "M3 1L15 8 3 15Z");
  $("mute").hidden = $("meter").hidden = $("captions").hidden = true;
  voiceTip();
  $("heard").textContent = $("answer").textContent = "";
}
function failed(s, e) {
  if (session !== s) return;
  endCall();
  issue(e);
}
async function startCall() {
  const s = {
    muted: false,
    noise: 0.0015,
    loud: 0,
    queue: [],
    audio: [],
    blocks: [],
    ticks: cfg.ticks,
    played: 0,
    skipped: 0,
    holds: 0,
    gapSeconds: 0,
    buffered: $("buffered").checked,
    minEpoch: 0,
    streamOrder: Promise.resolve(),
    local: cfg.provider === "local",
  };
  session = s;
  $("buffered").disabled = true;
  issue(null);
  resetView();
  $("call").classList.add("on");
  $("callText").textContent = "End call";
  $("call").querySelector("path").setAttribute("d", "M2 2h12v12H2Z");
  state("Connecting…");
  try {
    if (!navigator.mediaDevices?.getUserMedia || !ctx.audioWorklet)
      throw Error("Open the localhost link in Chrome or Safari to use your microphone.");
    const resume = ctx.resume();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
    if (s !== session) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    s.stream = stream;
    await resume;
    worklet ??= ctx.audioWorklet.addModule("/microphone.js").catch((e) => {
      worklet = null;
      throw e;
    });
    await worklet;
    if (s !== session) return;
    s.input = ctx.createMediaStreamSource(stream);
    s.node = new AudioWorkletNode(ctx, "microphone", {
      channelCount: 1,
      channelCountMode: "explicit",
    });

    s.h264 = await canDecode;
    if (session !== s) return;
    const socket = (s.socket = new WebSocket(
      `ws://${location.host}/call/${$("model").value}?h264=${s.h264}&provider=${cfg.provider}&buffered=${s.buffered}`,
    ));
    socket.binaryType = "arraybuffer";
    socket.onclose = (e) =>
      failed(s, e.reason || "The call disconnected. Start again to reconnect.");
    socket.onmessage = ({ data }) => {
      if (session !== s) return;
      if (typeof data === "string") {
        const msg = JSON.parse(data);
        if (msg.ready) {
          s.node.port.onmessage = ({ data }) => capture(s, data);
          s.input.connect(s.node).connect(ctx.destination);
          s.clock = setInterval(() => {
            send(s, { played: s.played, underrun: !!s.underrun });
            s.underrun = false;
          }, 100);
          send(s, { mode: $("model").value });
          $("mute").hidden = $("meter").hidden = false;
          $("mute").textContent = "Mute mic";
          $("tip").textContent = s.local
            ? "Local voice · Pause for a reply. Speak again to interrupt."
            : "GPT-Live · Speak naturally, including during a reply.";
          state("Listening");
          $("delivery").hidden = false;
          $("delivery").textContent = "Waiting for frame 0";
          requestAnimationFrame(() => show(s));
        }
        if (msg.cancel != null) {
          s.minEpoch = msg.cancel;
          cancelSpeech(s);
        }
        if (msg.retry) {
          s.waiting = false;
          state("Listening");
          issue("I couldn't hear that. Try again.");
        }
        if ("heard" in msg || "answer" in msg) {
          if ("heard" in msg) $("heard").textContent = msg.heard;
          if ("answer" in msg) $("answer").textContent = msg.answer;
          $("captions").hidden = !$("heard").textContent && !$("answer").textContent;
          if (s.waiting) state(msg.answer ? "Rendering…" : "Thinking…");
        }
        return;
      }
      s.streamOrder = s.streamOrder.then(() => receiveBlock(s, data)).catch((e) => failed(s, e));
    };
    stream.getAudioTracks()[0].onended = () =>
      failed(s, "Microphone disconnected. Start again to reconnect.");
  } catch (e) {
    if (s !== session) return;
    endCall();
    issue(
      e.name === "NotAllowedError"
        ? "Allow microphone access for this site and start again. If needed, open this link in Chrome."
        : e,
    );
  }
}

// Send the complete microphone timeline, including overlap and quiet frames.
// Local voice also uses boundary hints. GPT-Live handles its own turn decisions.
function capture(s, chunk) {
  if (s !== session || s.socket.readyState !== WebSocket.OPEN) return;
  if (s.socket.bufferedAmount > 192000) {
    failed(s, "Microphone uplink fell behind. Reconnect to try again.");
    return;
  }
  if (s.muted) chunk.fill(0);
  let energy = 0;
  for (const v of chunk) energy += v * v;
  const level = Math.sqrt(energy / chunk.length) / 32768;
  $("meter").firstElementChild.style.width = Math.min(100, level * 700) + "%";
  s.audio.push(chunk);
  if (s.audio.length === 4) {
    const packet = new Int16Array(s.local ? 1280 : 3840);
    s.audio.forEach((part, i) => {
      if (!s.local) packet.set(part, 960 * i);
      else
        for (let j = 0; j < 320; j++) {
          const k = j * 3;
          packet[i * 320 + j] = (part[k] + part[k + 1] + part[k + 2]) / 3;
        }
    });
    s.socket.send(packet.some((v) => v !== 0) ? packet : new ArrayBuffer(0));
    s.audio = [];
  }
  if (s.muted) return;
  const loud = level > Math.max(s.speaking ? 0.006 : s.talking ? 0.018 : 0.009, s.noise * 3);
  if (!s.speaking) {
    if (!loud) s.noise = Math.min(0.012, s.noise * 0.96 + level * 0.04);
    s.loud = loud ? s.loud + 1 : 0;
    if (s.loud < (s.talking ? 6 : 3)) return;
    issue(null);
    s.speaking = true;
    s.quiet = 0;
    s.duration = 0;
    s.waiting = false;
    if (s.local) {
      cancelSpeech(s);
      send(s, { mic: "start" });
    }
    state("Hearing you");
  }
  s.quiet = loud ? 0 : s.quiet + 1;
  if (loud) s.lastVoice = performance.now();
  if (s.quiet >= 27 || ++s.duration >= 980) {
    s.speaking = false;
    s.loud = 0;
    if (s.local) {
      s.waiting = true;
      send(s, { mic: "end" });
      state("Transcribing…");
    } else state("Listening");
  }
}
async function decode(data, h264, count) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const parts = [];
  let off = 0;
  for (let i = 0; i < count; i++) {
    const size = view.getUint32(off);
    off += 4;
    parts.push(data.subarray(off, off + size));
    off += size;
  }
  if (off !== data.length) throw Error("Incomplete video block");
  if (!h264)
    return Promise.all(
      parts.map((bytes) => createImageBitmap(new Blob([bytes], { type: "image/jpeg" }))),
    );
  const frames = [];
  let failure;
  const decoder = new VideoDecoder({
    output: (f) => frames.push(f),
    error: (e) => {
      failure = e;
    },
  });
  try {
    decoder.configure(codec);
    parts.forEach((part, i) =>
      decoder.decode(
        new EncodedVideoChunk({ type: i ? "delta" : "key", timestamp: i * 40000, data: part }),
      ),
    );
    await decoder.flush();
    if (failure || frames.length !== count) throw failure || Error("Video was incomplete");
    return frames;
  } catch (e) {
    frames.forEach((f) => f.close());
    throw e;
  } finally {
    if (decoder.state !== "closed") decoder.close();
  }
}

// Keep the entire native video timeline, including in-flight speech after a cut.
// Audio cancellation changes output sound and the plot, never the video frames.
function cancelSpeech(s) {
  for (const { player, block, start } of s.queue) {
    if (!block.speechSamples || block.muteFrom != null) continue;
    block.muteFrom = Math.max(0, Math.ceil((ctx.currentTime - start) * fps));
    player.stop();
  }
  s.talking = false;
  if (!s.speaking && !s.waiting) state("Listening");
}
// Early blocks follow the previous one at 25 fps. Late blocks start immediately
// in direct mode. Measure gaps on the audio clock, even between screen refreshes.
function scheduleBlock(s, now, duration) {
  const reserve = s.buffered ? (s.started ? 0.025 : 0.48) : 0;
  const start = Math.max(now + reserve, s.playUntil ?? 0);
  if (s.started && start > s.playUntil) {
    s.holds++;
    s.gapSeconds += start - s.playUntil;
  }
  s.playUntil = start + duration;
  s.started = true;
  s.starved = false;
  return start;
}
async function receiveBlock(s, packet) {
  if (s !== session) return;
  const size = new DataView(packet).getUint32(0);
  const block = JSON.parse(new TextDecoder().decode(new Uint8Array(packet, 4, size)));
  const offset = 4 + size;
  // Keep only the encoded video for the last seven blocks. No saved voice.
  block.video = new Uint8Array(packet.slice(offset + block.audioSize));
  block.h264 = s.h264;
  const count = block.motion.length;
  const frames = await decode(block.video, s.h264, count);
  if (s !== session) {
    frames.forEach((f) => f.close());
    return;
  }
  const stale = block.speechSamples && (block.epoch < s.minEpoch || (s.local && s.speaking));
  const buffer = ctx.createBuffer(1, count * 960, 24000);
  if (stale) block.muteFrom = 0;
  else if (block.audioSize) {
    const pcm = new Int16Array(packet.slice(offset, offset + block.audioSize));
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) samples[i] = pcm[i] / 32768;
  }
  const player = ctx.createBufferSource();
  player.buffer = buffer;
  player.connect(ctx.destination);
  const start = scheduleBlock(s, ctx.currentTime, buffer.duration);
  player.start(start);
  s.queue.push({ frames, player, start, end: s.playUntil, block });
}
function show(s) {
  if (s !== session) return;
  const now = ctx.currentTime;
  while (s.queue.length && s.queue[0].end <= now) {
    const item = s.queue.shift();
    s.played = Math.max(s.played, item.block.start + item.frames.length);
    release(item);
  }
  const current = s.queue[0];
  if (current && now >= current.start) {
    s.starved = false;
    const { block, frames, start } = current;
    const i = Math.min(frames.length - 1, Math.floor((now - start) * fps));
    if (s.lastFrame !== block.start + i) {
      s.skipped += block.start + i - (s.lastFrame ?? -1) - 1;
      s.lastFrame = block.start + i;
      s.played = Math.max(s.played, s.lastFrame);
      if (!current.visible) {
        current.visible = true;
        if (s.blocks.length === cfg.blocks) s.blocks.shift();
        s.blocks.push(block);
        if (block.speechSamples && !block.response && block.muteFrom == null) {
          s.wait = s.lastVoice ? performance.now() - s.lastVoice : null;
          s.waiting = false;
        }
      }
      s.tick = s.blocks.slice(0, -1).reduce((n, b) => n + b.motion.length, 0) + i;
      $("delivery").textContent = delivery(s, block, i);
      avatarCanvas.drawImage(frames[i], 0, 0, 512, 384);
      lastReply = s;
      drawMetrics(s, s.tick);
      s.talking = i * 1920 < block.speechSamples && block.muteFrom == null;
      if (!s.speaking && !s.waiting) state(s.talking ? "Speaking" : "Listening");
    }
  } else if (s.started && !current) {
    if (!s.starved) {
      s.underrun = s.buffered;
      s.starved = true;
    }
    if (!s.speaking && !s.waiting) state("Waiting for video…");
    if (s.blocks.length) {
      const last = s.blocks.at(-1);
      $("delivery").textContent = delivery(s, last, last.motion.length - 1);
    }
  }
  requestAnimationFrame(() => show(s));
}

function playbackStats(s, now) {
  const gap = Math.max(0, now - s.playUntil);
  const stalls = s.holds + (gap > 0 ? 1 : 0);
  const total = Math.round(1000 * (s.gapSeconds + gap));
  return `${s.skipped} skipped · ${stalls} ${stalls === 1 ? "stall" : "stalls"} · ${total} ms stalled`;
}
function delivery(s, block, i) {
  return `${cfg.models[block.mode][0]} · Frame ${block.start + i} · ${playbackStats(s, ctx.currentTime)}`;
}
async function reviewFrame() {
  const run = review;
  if (!run) return;
  const tick = (run.tick = Number($("reviewTick").value));
  let i = tick;
  const block = run.blocks.find((b) => {
    if (i < b.motion.length) return true;
    i -= b.motion.length;
    return false;
  });
  if (!block) return;
  lastReply = run;
  state(cfg.models[block.mode][0] + " · Frame " + (block.start + i));
  $("reviewLabel").textContent = block.speech[i]
    ? i >= (block.muteFrom ?? Infinity)
      ? "Speech input · muted playback"
      : "Speech input"
    : "Quiet input";
  drawMetrics(run, tick);
  const token = (run.token = {});
  try {
    const frames = await decode(block.video, block.h264, block.motion.length);
    if (run === review && run.token === token) avatarCanvas.drawImage(frames[i], 0, 0, 512, 384);
    frames.forEach((f) => f.close());
  } catch (e) {
    if (run === review) issue(e);
  }
}
