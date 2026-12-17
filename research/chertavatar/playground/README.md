# ChertAvatar playground

Open the [private playground](http://127.0.0.1:18771/) over SSH. One H100
worker serializes rendering across both tabs.

## Prompt

Select a model, type a short English prompt (up to 240 characters and
20 seconds of speech) and press **Generate reply**. Each run starts a
fresh conversation. Piper Lessac reads the text aloud on the VM, which
sends 20 ms of audio at a time to the selected voice provider. GPT-Live
uses the demo's LiveAgent with Marin and incurs OpenAI usage charges.
Local mode uses Whisper, Qwen3 and Piper. Neither mode needs a microphone.

The VM starts the prompt when the first avatar block is ready. The demo's
ContinuousRunner generates frames through listening, waiting and speaking.
The first block covers one second. The default uses 1.28-second blocks
at the model's native 25 Hz. The optional checkpoint runner sends 640 ms
segments after the first block. The VM preserves late frames as playback gaps.
It packages the original H.264 stream and both voices in an MP4. Playback
starts on demand once the entire file is in the browser. **End of prompt**
seeks to the start of the response delay. Use **Save MP4** before clearing,
replacing or leaving the replay. The VM keeps no prompt replay library.

### Try interruptible playback

In **Prompt**, select **Checkpoint 16 + 7**, then repeat the same prompt
with **Two steps**. Each live provider request can cost money and may yield
a different reply. The [offline replay](../phase2/README.md) holds the voice and
packet timing fixed without opening a provider session.

The 16 frames cover 640 ms. The 7 additional ticks preserve 280 ms of audio
lookahead. While the speaker is still sending audio, the renderer can start
at 920 ms of available audio instead of 1,560 ms. A finished utterance can
need less. A checkpoint can replace listening video only before delivery.
Late work leaves the original timeline intact. The 16 + 3 and 16 + 0
options test shorter lookahead and have shown articulation regressions.
Recorded test keeps its fixed 32-frame timeline.

**Checkpoint 16 + 7 · Paired H.264** is a separate Prompt experiment.
It sends each segment immediately and lets the second use the first as a
compression reference. If cancellation replaces an encoded second half, the
encoder rebuilds its state from the sent first half. A byte mismatch forces a
fresh keyframe. The browser call path opens a new decoder for each packet and
therefore rejects this mode. The original **Two steps** remains the default.

Use a single renderer owner, 512 × 384 and the default pause setting for this
experiment. Keep the optional native 32-frame pause extension disabled.
Choose **Two steps** to return to ordinary playback. End the current call
before changing modes. See [measured limitations](../PHASE2.md).

### What the models share

The selector compares inference settings on one AvatarForever backbone.
The GPU worker owns one renderer. `Renderer.select` attaches the trained
adapter for two-step inference or detaches it for four steps, then sets
the corresponding noise schedule. Each replay starts with fresh state.
The shared generator in `../replay/fixed.py` calls the same backend for
audio conditioning, transformer inference and VAE decoding.

| Setting | What changes |
| --- | --- |
| Two steps | Distilled adapter and two sampling steps |
| Four steps | Original weights and four sampling steps |
| Quiet stop | Two steps with a listening cue and a split at a speech cutoff |
| Strict history | Compute a separate history cache before rendering the halves |
| Temporary history | Carry temporary attention state between the halves |
| Weak anchor | Adjust the history contribution at selected speech onsets |
| Earlier cue | Advance a known listening cue in Recorded test only |

`renderer.py` shares joint rendering and the prefix and suffix operations
in `../replay/history.py`. Prompt receives audio incrementally. Recorded
test knows the cut in advance and can check history between halves. Keep
the different sources of timing information separate to avoid giving the
streaming experiment future audio. CPU postprocessing overlaps GPU work
in both tabs for every setting.

### Shared playback scheduling

The original 32-frame Prompt variants use the same deadline rule. Checkpoint variants use a separate replaceable queue. Each run measures its
own rendering cost. Fixed reply provides the same paced audio for all
variants. Recorded test has all its audio upfront and needs no wait
decision. The deadline rule only applies while the first speech block
is filling and the original scheduler would otherwise generate more
listening video.

The rule estimates the time to receive the missing audio at real-time
speed. It adds the slowest of the last four measured render-to-ready
durations, including encoding, plus a 100 ms safety margin. It waits only
when that fits within the video already ready to play. The VM rechecks
as audio arrives and playback advances. If the estimate no longer fits,
it falls back to rendering listening video. Without a full-history render
sample, it uses the original scheduler. This never discards queued frames
or changes the speech audio. Each block records whether the scheduler
deferred a listening decision, even if it ultimately rendered silence.

Select **Fixed reply** and choose an audio arrival time to compare the
same six seconds of speech across runs. This bypasses the voice API and
feeds 20 ms packets at real-time speed. The delay starts at the first
packet. Benchmark output goes to `runs/playground/listening-*`.

Run these separately with the VM idle. The first compares the original
Two steps policy with the shared default. The second runs the original 32-frame Prompt
variants at one audio arrival time.

```sh
.venv-avatarforever/bin/python research/chertavatar/playground/bench_listening.py --deadline
.venv-avatarforever/bin/python research/chertavatar/playground/bench_listening.py --all-models --starts 2400
```

Use the total time from first injected audio to audible reply, VM stalls,
and rendering cost through the first speech block together. The playback
queue segment alone can shrink if the scheduler moves a wait earlier.

#### Deadline pilot on one H100, 2026-12-14

One paired pass used the same six-second clip and seed, alternating the
order of the two schedules. Delay is from first packet injection to
audible playback. The decoded reply audio matched sample for sample
after alignment. Both arms had zero VM stalls.

| Arrival | Original delay | Deadline delay | Original queue | Deadline queue |
| --- | ---: | ---: | ---: | ---: |
| 2.40 s | 3719 ms | 2439 ms | 1149 ms | 262 ms |
| 2.72 s | 3400 ms | 3399 ms | 1140 ms | 1153 ms |
| 3.04 s | 3080 ms | 3080 ms | 894 ms | 888 ms |
| 3.36 s | 2760 ms | 2760 ms | 561 ms | 562 ms |

Only the 2.40 s case changed a scheduling decision. The first speech
block started at frame 121 instead of 153, saving 1.28 s. Mean delay
fell by 320 ms and mean playback queue time by 220 ms. Mean cumulative
renderer time through the first speech block went from 3370 to 3220 ms.
The other three cases kept the original block boundaries. Repeat with
more arrival timings and provider jitter before generalizing the latency gains.

### Reading the charts

For typed prompts, reply latency runs from the last audible prompt window to
the start of the first audible reply window on the VM (20 ms resolution,
−46 dBFS RMS). It excludes prompt synthesis, startup, packaging and download.
The expanded bar separates eight stages. They add up to one observed delay.

1. **Voice model response** includes turn detection and the provider connection.
2. **Collect audio** ends when enough input has arrived for this segment.
3. **Wait for renderer** ends when the worker requests rendering.
4. **Avatar render** covers the render that supplied the first audible reply.
5. **Dispatch and encode** includes worker overhead, frame analysis and compression.
6. **Hold before send** keeps encoded video replaceable while the player catches up.
7. **Playback queue** covers media already ahead of the new packet.
8. **Leading silence** ends at the first audible 20 ms window.

If a segment starts with another packet or its readiness time is unavailable,
the chart combines stages 2–3 as audio context, 5–6 as VM overhead and 7–8
as playback wait. Two speculative listening segments can share one render.
Both show the same render time. Do not sum them to estimate GPU utilization.

When the voice model starts responding before the prompt ends, the stages
overlap and the bar is omitted. Motion shows mean absolute RGB change
before compression, measured every fourth pixel in both axes and scaled
to a percentage of 255. Shading marks avatar speech in 40 ms windows.
Head motion, lighting and background changes also count. Render latency
shows wall time for each block. Live resources cover the entire machine.

Two steps uses the trained adapter and Four steps uses the original
schedule. Both keep the original avatar prompt throughout silence. There
is no frame interpolation or mouth correction. Quiet stop explicitly uses
a listening prompt during idle blocks and a fully quiet final half-block.
Weak anchor applies at reply onset. Split experiments use joint inference
until two blocks of history are available. Earlier cue needs a known
restart and appears only in Recorded test.

## Recorded test

Choose a model and interruption time. Selecting a model replays a matching
cached run if available. Generate clip always renders again. The VM caches
up to 24 recorded runs in memory until shutdown. Use the same cut and
portrait for sequential comparisons. The CSV includes original lip metrics,
motion and speech activity.

### CPU and GPU overlap

In Prompt the GPU worker hands completed RGB frames to a separate CPU
worker for motion scoring, resampling and H.264 encoding. The next render
can start when the scheduler has enough audio and the queue has room.
The listening sweep prints the wall time spent in CPU postprocessing
during later render calls, followed by eligible CPU wall time. It excludes
the last block because no subsequent render is observed. The measurements
cover only the blocks included in the replay.

In Recorded test one CPU worker processes each block while the GPU owner
renders the next. The worker computes metrics, drives the mouth tracker,
encodes JPEGs and publishes in order. There is at most one CPU job in
flight. The last job completes before the run becomes available in the cache.

Both paths expose per-block `renderStartMs`, `ms`, `cpuStartMs` and
`cpuMs`. Times are relative to the start of the recorded job or to the
first playable Prompt block. In Prompt, setup before playback has negative
timestamps. Use `pipeline.overlap(blocks)` to intersect the intervals.
Renderer wall time includes GPU synchronization and RGB readback. The
overlap metric cannot establish GPU kernel occupancy. CPU wall time
includes subprocess waits. It excludes the separate hash task and final
MP4 packaging.

## Enable the demo voice

From the Mac, enter the following command and supply a project key with
access to `gpt-live-1.1` at the hidden terminal prompt.

```sh
ssh -t milo-instance-1 'cd ~/realtime-research && .venv-avatarforever/bin/python -m research.chertavatar.playground.live_voice'
```

Setup opens a brief, potentially billable session without microphone audio.
After successful verification it stores the key on the VM at
`~/.config/chert/playground.key` with mode 0600. Refresh the playground
and check for GPT-Live before pressing Generate reply. On the next service restart the worker skips
loading local speech models, releasing their GPU memory.

A process override of `CHERT_PLAYGROUND_VOICE=local` forces local voice.
An override of `CHERT_PLAYGROUND_VOICE=gpt-live` uses the demo's own
`OPENAI_API_KEY` setting instead of the playground key.

## Start and stop

On the prepared VM, run from ~/realtime-research with an idle GPU.

```sh
mkdir -p runs/playground
tmux new-session -d -s chert-playground 'exec .venv-avatarforever/bin/python -u research/chertavatar/playground/server.py > runs/playground/server.log 2>&1'
tail -f runs/playground/server.log
```

Startup verifies the model and adapter hashes and loads the checkpoint.
The VM port listens on loopback only. From the Mac, if the tunnel is down,
leave this command running in a terminal.

```sh
ssh -o ExitOnForwardFailure=yes -NT -L 127.0.0.1:18771:127.0.0.1:18771 milo-instance-1
```

To release the GPU, stop the dedicated service on the VM with
`tmux send-keys -t chert-playground C-c`. Closing the tab leaves the
service and VM running. Stop the foreground tunnel with Ctrl+C. To
close the original background tunnel on the Mac, use
`ssh -S /private/tmp/chert-milo-18771-$(id -u).sock -O exit milo-instance-1`.

## Environment

The VM uses Python 3.11 with PyTorch 2.7.1 cu128, the pinned packages in
infra/requirements-avatarforever.txt and both editable vendor/avatarforever
packages. The VM has a snapshot of the vendor source without Git metadata.
The research loader checks its transformer hash. The service also needs
fastapi, uvicorn, psutil, nvidia-ml-py, ffmpeg, tmux, transformers 4.57.1,
accelerate, scipy, av 15.1.0 with libx264, piper-tts 1.3.0 and onnxruntime 1.32.0.
The demo bridge uses livekit 1.2.0, websockets 15.0.1, openai 2.54.0 and
pydantic-settings 2.16.1. The separate
.venv-mouth Python 3.11 environment uses ../requirements-score.txt so the
MediaPipe dependencies stay isolated. The installation logs are under
runs/playground on the VM. The CPU tests run from this directory with
`../../../.venv-avatarforever/bin/python -m unittest -v`.

The prepared VM also contains these model directories under
~/chert-study-inputs/talk. Each has a revision file recording the source.
The server runs with Hugging Face offline mode enabled.

| Folder | Source | Revision |
| --- | --- | --- |
| asr | openai/whisper-small.en | e8727524f962ee844a7319d92be39ac1bd25655a |
| chat | Qwen/Qwen3-4B-Instruct-2507 | cdbee75f17c01a7cc42f958dc650907174af0554 |
| voice | rhasspy/piper-voices, en/en_US/lessac/medium ONNX and JSON | 8906ee338f2b6ae9049217f711d93875525f4eb6 |

The model root is ~/chert-study-inputs. It supplies checkpoints/ and
sampler.pt. The trained two-step adapter is experimental. No checkpoint or
private recording is bundled here. The fixed input is the first six seconds
of mono 48 kHz audio from the handoff's lab/outputs/qual-v2-media/clip-01.mp4.
The portrait is call07. See the in-app credits for the original recording.
Use this fixture for private evaluation only.

## Recorded test interpretation

- All runs start at seed 12029 after 89 native ticks of silent history.
  Each clip contains seven 32-frame blocks at 25 Hz. RGB frames are scored
  before JPEG transport. The browser plays frames against a shared audio
  clock. Under load it may skip frames. Use the scrubber for inspection.
- Four steps uses the original schedule. Two steps loads the trained sampler
  adapter. Earlier cue changes the first block before the natural restart.
  Strict and Temporary split every block. Weak anchor adds the 6% pull at
  restart blocks. Quiet stop splits the cut block and quiets the first
  entirely silent half and following block. With interruption off, Quiet
  stop reduces to the two-step renderer.
- The simulation inserts silence, then resumes the remaining waveform at a
  block boundary. Moving the cut by 40 ms can change pause length. The
  4.12 s example was selected after observing a visible difference. There
  is no real-time barge-in, ground-truth face or 260-to-60 ms replication
  in this test. A closed mouth during a pause can coexist with weak speech.
- Inner lip distance / mouth width uses MediaPipe landmarks 13, 14, 61
  and 291. Closure is the first of three successive ticks below 0.08.
  The late open rate uses tracked ticks above 0.08 after 320 ms until restart.
  A reopening can occur after any measured closure. Time to close is a media
  timestamp difference. Server render times exclude landmark scoring and
  network transport. Resources are machine-wide samples, not process peaks.
  CSV rows repeat their block's wall-clock telemetry on each native frame.
