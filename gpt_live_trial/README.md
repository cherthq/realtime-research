# GPT-Live 1.1 voice comparison

The control and trial are two private websites backed by one avatar renderer. Open the control on port 18821 or the GPT-Live trial on port 18837. End the current call before switching. Both sites share the same admission lock, portrait catalog, session manager and GPU pool.

The trial streams microphone audio to GPT-Live over a server-side WebSocket. GPT-Live produces the Marin voice. Its audio enters the paired audio/video buffer, where AvatarForever renders the mouth motion and LiveKit publishes the matching audio to the browser. The caller can interrupt during playback.

GPT-Live can delegate a question to Chert while the audio stream continues. Chert can inspect a fresh frame from a shared webcam, look up a public fact with citations, or search the bundled public documentation about the demo queue, call limits and portrait gallery. The backend returns evidence to the same voice session. Source links appear with the spoken caption. The conversation history used for delegation lasts for the current call.

Enable webcam and internet lookups with `CAMERA_VISION=true` and `WEB_SEARCH_ENABLED=true` in the backend environment. The caller must share a camera for visual questions. Document retrieval uses the repository files locally and requires no vector database. The ElevenLabs voice settings apply to the control.

The default gallery uses the [Chert profile](profile.py), covering the avatar's name, the company and the model powering the call. Its product facts come from [Chert's website](https://chert.dev/). Named [SDK characters](../facetime/README.md#character-selection-through-the-sdk) instead pin their own image, personality and supported voice for each call while retaining the shared conversation, camera and lookup rules.

## Run on a prepared Chert host

Follow the [demo setup](../docs/recreate-demo.md) to install the dependencies, build the client and configure the renderer and LiveKit. Supply an OpenAI project key with access to `gpt-live-1.1` in the backend environment. The existing baseline uses its configured speech credentials.

```sh
.venv-realtime/bin/python -m gpt_live_trial.preview
```

The default factory is `realtime.app:create_app`. Set `--base-factory package.module:factory` to use a prepared private preview with its own avatar checkpoint and defaults. The process opens two loopback listeners. Start it on a free GPU or through the host's existing worker handoff so only one process owns the renderer.

To access the two websites from a laptop, forward both loopback ports through the authorized SSH connection. Choose free local ports if either is already in use.

```sh
ssh -N -L 18821:127.0.0.1:18821 -L 18837:127.0.0.1:18837 ubuntu@GPU_HOST
```

The trial exposes its identity at `/api/preview/provider`. A live call reports `gpt-live-1.1` in the session's `voice_model`. Each started trial uses billable OpenAI Live session time. Ending the call closes the upstream session.

## What to compare

Use the same portrait, microphone and prompts on both sites. Try an ordinary question, a factual correction while the avatar is still speaking, a brief “mm-hm,” and a question about something you mentioned earlier. Time the first audible answer at the browser and the end of audible speech after a correction. Capture what the caption says and which words actually play. The GPU can buffer synchronized audio and video after the voice model has already reacted.

Run the local regression checks with `python -m pytest -q gpt_live_trial`. They cover microphone transcript grouping, silence at the speech boundary, brief pauses, explicit interruptions, and single-call admission across both sites.

Private repair diagnostics (default off): `GPT_LIVE_VAD_SHADOW=true` records CPU
caller-onset observations without cutting audio. It is not an echo or intent
classifier. `GPT_LIVE_BOUND_OUTPUT_RECOVERY=true` makes a cancellation quarantine
exceeding five seconds fail visibly with a reconnect instruction; it never uses
the deadline as permission to resume. The existing quiet-gap release remains
unverified. Neither flag repairs native FaceTime buffers. See the
[repair results](../docs/avatar-experiment-log.md)
before enabling either in an isolated trial. Install the pinned app requirements
for the optional WebRTC VAD dependency. A POSIX cache-permission test requires Linux.

The optional backend setting `GPT_LIVE_PRESERVE_PAUSES=true` enables a private
continuous-PCM experiment. It prevents partial avatar chunks from inserting
silence at a soft speech pause, but the H100 comparison increased first-output
delay. It is **off by default and not promoted to the demo**. See the
[continuity experiment](../docs/avatar-experiment-log.md) before enabling it;
this is not a latency or handset lip-sync fix.

The [experiment log](../docs/avatar-experiment-log.md) records the browser replay results, timing measurements and open issues. To call this preview from an iPhone, follow the [FaceTime setup guide](../facetime/README.md).

OpenAI documents the session and continuous audio event format in its [GPT-Live guide](https://developers.openai.com/api/docs/guides/live) and [WebSocket audio guide](https://developers.openai.com/api/docs/guides/voice-websockets).

## Microphone upload timing

Uploads preserve caller samples and split them into at most 20 ms packets. The
input pacer allows only 40 ms of burst credit and at most 1.05x catch-up, so a
queued batch cannot drain immediately after a transport delay. Normal realtime
capture continues during avatar speech and interruption.

Voice diagnostics include scalar pacing waits, the largest one-second upload
window, send gaps and a sanitized provider error code. These are transport
measurements, not response latency or evidence that every word was heard. An
active provider failure still stops the call; rejected audio is not silently
replayed in a new conversation. The private validation status is recorded in
the [V1 progress log](../docs/avatar-experiment-log.md).

## Warm call startup

GPT-Live workers overlap renderer preparation, LiveKit publication, the voice
connection, and the optional call recorder. Other voice providers keep their
existing startup order. Media publication starts when the renderer and transport
are ready; the session response still waits for voice readiness and the recorder's
avatar-audio subscription, so a caller is not admitted before recording is ready.
Recording connection failures are bounded and shown in call logs without blocking
the conversation. Cold model loading completes before opening voice sessions.

`metrics.startup.events_ms` and `call_startup` log entries report monotonic offsets
for each stage, caller connection, first captured video, and first non-silent audio.
These are server measurements, not handset playback or FaceTime ringing times.
They contain no prompts, transcripts, credentials, or media. Health reports
`call_startup_state` as `warming`, `busy`, or `ready`.

Startup failures and cancellation drain parallel tasks before room/voice/GPU
cleanup. Warm renderer reuse, single-call admission, rendering geometry, media
pacing, prompt configuration, and the private FaceTime greeting stay unchanged.
A failed GPU operation may still retire the process through its existing recovery
path. Neither recording nor paid voice connections are opened for idle standby.

Validate on the existing warm host with a synthetic receiver, then compare on a
physical FaceTime handset. Keep first video, first audible response, and ringing
separate. The target is first media within three seconds of bridge readiness;
it is not a guarantee for cold loads, failed connections, or handset networking.

## Cached FaceTime greeting

The authenticated `POST /api/sessions/{id}/greet` request still waits for the
FaceTime adapter's bridge-ready signal. A valid local greeting cache supplies the
complete 48 kHz PCM immediately. AvatarForever renders that audio using the current
call's image and continuous model history; `AudioClock.push_pair` publishes each
frame with its matching PCM. There is no independent audio player, canned video
splice, renderer reset, or additional connection to Chert. This removes voice
generation latency; native video rendering and FaceTime transport still take time.

The opening plays once per session. Actual caller words can interrupt it; queued
audio and video follow the existing epoch cancellation path. The live model is
told what the prerecorded opening says and instructed to wait for the caller.
The normal recorder receives the same published tracks, and the transcript ledger
uses cached caption offsets. Browser calls remain caller-first unless an authorized
client explicitly requests a greeting.

Prepare the cache explicitly on the existing host using its configured OpenAI key
and a private file containing the exact current prompt:

```sh
.venv-realtime/bin/python -m gpt_live_trial.prepare_greeting \
  --env-file /private/path/to/runtime.env \
  --instructions-file /private/path/to/current-prompt.txt \
  --cache-dir runs/greeting-cache --recording
```

This uses one short billable GPT-Live session, with no GPU, LiveKit room, FaceTime
call, or ongoing idle voice connection. Omit `--recording` only for a deployment
without call recording. It rejects a generated transcript that differs from the
fixed opening, including the recording notice. Cache files are private, bounded,
checksum-validated and atomically replaced; they are never committed. The key
includes the model, voice, prompt hash, exact greeting, sample rate and format
version. Changed prompts/voices/notices or missing/corrupt caches fall back to the
live greeting until this preparation command is run again. Image changes remain
safe because video is rendered live. Diagnostics report `greeting` as `ready`,
`cached`, `miss`, `live_fallback`, or `skipped_caller_started` without exposing files
or prompt contents. Removing the cache files disables reuse on subsequent calls.
