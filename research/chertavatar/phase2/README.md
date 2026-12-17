# Replaying the checkpoint experiments

Start in `research/chertavatar`. Read the [findings and limitations](../PHASE2.md)
before using a timing number. Nothing in this directory launches a demo or contacts
a voice service. The interactive playground has a separate, potentially billable
voice path.

## 1. Check the numbers without recordings or a GPU

Use Python 3.11 in a clean environment.

```sh
python -m pip install numpy==1.26.4 pandas==2.2.3
python -m phase2.evidence
python -m unittest test_phase2
python -m phase2.figure
```

The [small numeric tables](../evidence/phase2/) contain timings, counts and
method labels. The first command after installation recomputes per-recording
statistics and paired changes. The last command rebuilds the timing figure.
The tables cannot reconstruct the images, verify the
original PCM or measure a phone. The private exporter checks waveform equality
**before** removing hashes. A row with a different phase is a timing variation
of the same recording.

To exercise the real queue, filter, receiver clock and cancellation code on
a CPU, use a second environment with the playback dependencies. In a Linux shell
run the following from the same directory.

```sh
python -m pip install numpy==2.2.6 scipy==1.16.2 av==15.1.0 livekit==1.2.0 pillow==12.3.0
export PYTHONPATH="$PWD/../..:$PWD:$PWD/playground"
python -m unittest test_stream test_prompt test_protocol
node --test playground/test_prompt.cjs playground/test_playback.cjs
results="$(mktemp -d)"
python -m phase2.simulate "$results/grid.csv" --grid
python -m phase2.simulate "$results/stress.csv" --stress
python -m phase2.simulate "$results/inset.csv" --inset
python -m phase2.simulate "$results/standby.csv" --standby
python -m phase2.simulate "$results/prefetch.csv" --prefetch
python -m phase2.simulate "$results/commit.csv" --commit
python -m phase2.simulate "$results/guarded.csv" --guarded
python -m phase2.simulate "$results/jitter.csv" --jitter
python -m phase2.simulate "$results/combined.csv" --combined
python -m phase2.simulate "$results/headroom.csv" --headroom
python -m phase2.simulate "$results/later.csv" --later
```

In the analysis environment, run `python -m phase2.schedules "$results"`
to rebuild the [virtual-clock summary](../evidence/phase2/schedules.csv).
For a fresh export of all tables, keep the two directories separate and
pass `--scans "$results"` to the `phase2.evidence --from-private` command below.

The simulator uses a virtual clock and placeholder pixels. It checks every
response sample for loss or repetition. It sweeps all 32 start positions,
20 and 100 ms audio deliveries, two renderer budgets and 0 or 40 ms transport.
The initial stress variants add one disruption at a time. The combined panel
introduces a 120 ms render delay, a 300 ms provider hold, and a 120 ms receipt
interval together on a 40 ms path. It then adds 0, 40, 80 or 120 ms to the
second speech packet only. Compare first sound and playback gaps separately.
The `--headroom` repeat uses these same disruptions. It holds the first
speech send rule fixed, varies the minimum slack required to attempt a
replacement and allows 160–280 ms for sending later speech. The reported
`exposed_ms` sums the period in each playing speech packet during which
the sender has handed off its successor. An interruption during this time
could leave an additional committed packet. This measures the vulnerable time
in an uninterrupted turn. It cannot predict when a human will interrupt.
The `--later` check changes the receipt interval to 100 ms and applies a
120 ms delay to packet three, four or five. Each run delays only one packet.
This tests whether the behavior seen on packet two persists later in the reply.

The optional prefetch
comparison substitutes the measured median front/back budgets for working
history, strict history computed inline and strict history with all setup
time hidden. The last case assumes the setup consumes no critical-path time,
even when the renderer is busy. These are scheduling tests.
They cannot establish actual GPU performance.

`--commit` changes the number of reported playback ticks left when sending a
continuation. `--guarded` adds a local timer only once playback is within the
ordinary four-tick send limit. `--jitter` delays the second speech packet by
40, 80 or 120 ms on a 40 ms connection. It tests a sudden change that a fixed
transit time would miss. A larger count of missed render deadlines can coexist
with zero playback gaps when the previous packet remains valid.

## 2. Run on an idle research H100

The [original GPU setup](../README.md#rerun-generation-and-scoring) still
applies. Prepare the base checkpoint, upstream source, pinned two-step
`sampler.pt` and the two demo portraits. The loader checks hashes in
[`replay/fixed.py`](../replay/fixed.py). The private two-step adapter is
required even for the test tone. A four-step checkpoint cannot substitute for
it. The streaming window code assumes BF16, two denoising steps, 512 × 384
and PyTorch attention. Run only one renderer per process. Hooks are local to
this experiment and restored after each evaluation.

Use absolute paths. The GPU environment in this study used Python 3.11.14,
PyTorch 2.7.1+cu128 and NumPy 2.2.6. PyAV 15.1.0, SciPy 1.16.2, LiveKit 1.2.0 and the
existing voice-agent dependencies must be importable by the GPU Python for
timed playback. If needed, set `CHERT_EXTRA_PACKAGES` to the matching Python
3.11 call environment's site-packages. The launcher appends it **after** the
GPU dependencies. The CPU scorer uses MediaPipe 0.10.21, OpenCV 4.11.0.86,
NumPy 1.26.4, FFmpeg and ffprobe.

```sh
export CHERT_ASSETS=/absolute/path/to/assets
export CHERT_RUNS=/absolute/path/to/saved/runs
export CHERT_GPU_PY=/absolute/path/to/avatar-env/bin/python
export CHERT_CPU_PY=/absolute/path/to/scoring-env/bin/python
export CHERT_OUTPUT="$(mktemp -d)"
bash phase2/replay.sh --dry-run pulse
bash phase2/replay.sh pulse
```

`pulse` generates a deterministic waveform locally. It checks transport without
private voice recordings. The `recovery` job also needs only the renderer and
generated audio. It exercises repeated cancellations and starts new responses
immediately or after 120–480 ms in one session per policy. Neither test
measures naturalness or speaking quality.
The launcher refuses a busy GPU, a second owner or a reused job directory.
The timeout is 1,600 seconds **per job**. Inspect `complete.json` and the exit
code. Keep job folders private. Movies may include both sides of a call.

## 3. Reproduce the research panels when the original inputs are available

The voice jobs use the existing synthetic provider captures on disk. See
[`traces.py`](traces.py) for the exact folders, checksums and crop boundaries.
The window and cache jobs use the original four recordings under
`$CHERT_ASSETS/continuous`, matched by [content hashes](../replay/cases.json).
No new dataset is downloaded. Stop on a failed job and use a new output root
for a rerun. The script accepts one explicit job at a time.

```sh
set -e
for job in control window matched cue32; do
  bash phase2/replay.sh "$job"
  bash phase2/replay.sh "$job-sc"
done
for job in restarts proof cache1 prefill1 math32 cuts16 answer20 mixed4 standby16 uncut4 joined8 recovery movies confirm16 guard4 clock codec paired4 splice8 paired-sc; do
  bash phase2/replay.sh "$job"
done
```

Return to the first analysis environment. Preserve the private directory
structure for local video review. The private exporter needs the MP4s and
FFmpeg on the path to check the decoded AAC tracks. The published tables
can be checked without them. No network access is needed.

```sh
python -m phase2.analyze windows "$CHERT_OUTPUT" control window
python -m phase2.analyze windows "$CHERT_OUTPUT" matched cue32
python -m phase2.analyze cache "$CHERT_OUTPUT" proof cache1 prefill1
python -m phase2.analyze playback "$CHERT_OUTPUT" math32 answer20 mixed4
python -m phase2.analyze playback "$CHERT_OUTPUT" joined8 --control temporary
python -m phase2.analyze cuts "$CHERT_OUTPUT" cuts16
python -m phase2.analyze cuts "$CHERT_OUTPUT" standby16
python -m phase2.analyze cuts "$CHERT_OUTPUT" confirm16
python -m phase2.analyze playback "$CHERT_OUTPUT" uncut4 --control stream7
python -m phase2.analyze playback "$CHERT_OUTPUT" guard4 --control stream7
python -m phase2.analyze playback "$CHERT_OUTPUT" paired4 --control stream7
python -m phase2.analyze cuts "$CHERT_OUTPUT" splice8
python -m phase2.analyze standby "$CHERT_OUTPUT" standby16 confirm16 uncut4 guard4
python -m phase2.evidence --from-private "$CHERT_OUTPUT" --evidence "$CHERT_OUTPUT/summary"
python -m phase2.figure --evidence "$CHERT_OUTPUT/summary"
python -m phase2.review "$CHERT_OUTPUT" math32 answer20 joined8 cuts16 standby16 mixed4 uncut4 paired4 splice8
```

The `restarts` job requires the original renderer output arrays. It makes two silent
comparisons using the existing 24 FPS frame selection on the unshifted first
case. Tick zero labels the end of the recorded pause. The visible mouth
opening can precede this marker. The separate VM recordings use 25 Hz.

The CPU-only `clock` job uses `CHERT_GPU_PY` with CUDA hidden so the imported
modules match playback. It loads no weights and starts no call. Run it in a
fresh process. Eight randomized blocks compare a 35 ms timer under ordinary
conditions, after a forced full collection, and with a young or full collection
scheduled 25 ms into the wait. The results measure sensitivity to a pause.
They do not estimate how often that pause occurs.

The CPU-only `codec` job uses the PyAV 15.1.0 encoder in `CHERT_GPU_PY` with
CUDA hidden. Set `CHERT_CODEC_PY` to use a separate environment with NumPy,
Pillow and PyAV. The job requires the raw arrays from `matched`. It encodes
the same pixels three ways and measures each boundary on the original model
clock. The cropped clips have a partial packet at the beginning. Count the
bytes and `pair_checks` **once per clip**, since they repeat for each edge.
For each complete group, the probe encodes a deliberately wrong second half,
discards it and checks that retrying with the correct half gives the same
bitstream as a single uninterrupted 32-frame encode.

The original `standby16` run could wait for a provider packet before checking for
a cut. The current feeder wakes as soon as the first reply is scheduled.
`confirm16` repeats the full interruption panel with that change. `guard4`
checks uninterrupted speech and tones. The additional `paired4` and `splice8`
comparisons vary only the encoder on the 16 + 7 path. The newer logs include
video size and timing of event loop polls and Python garbage collection.
Older rows leave those fields blank. Inspect `cut_error` before attributing a
difference in hold duration to the renderer. Real-time timing can vary on rerun.

Open `review/index.html` in Chrome or Edge. Keep the sibling job folders
next to it. The page only reads the chosen MP4s. Its clocks control review
playback. The measurement table comes from the VM logs.

## Implementation map

| File | Responsibility |
| --- | --- |
| [windows.py](windows.py) | Slice attention at native positions, preserve the prefix, cache per-step keys and values, and restore the sampler. |
| [resident.py](resident.py) | Hold a bounded set of renderer checkpoints for a single session. |
| [stream.py](stream.py) | Schedule generation, retire uncommitted listening frames and publish paired media. |
| [audio.py](audio.py) and [timing.py](timing.py) | Carry the resampling filter across packet boundaries and record the latency stages. |
| [pace.py](pace.py) and [score_movies.py](score_movies.py) | Replay packet arrivals, check the sent PCM and inspect decoded MP4 timestamps and landmarks. |
| [sound.py](sound.py) | Compare active 40 ms audio windows after AAC decoding, then check both the immediate and later tail of each mute. |
| [clock_probe.py](clock_probe.py) | Measure how Python collection pauses affect the cancellation timer in isolation. |
| [recovery.py](recovery.py) | Check late audio rejection, follow-up audio and checkpoint bounds during repeated interruptions. |
| [codec_probe.py](codec_probe.py) and [video_codec.py](../playground/video_codec.py) | Compare raw and decoded frames and keep the H.264 prediction chain across a replaceable suffix. |
| [bench.py](bench.py), [proof.py](proof.py), [cache_bench.py](cache_bench.py) and [prefill.py](prefill.py) | Measure lookahead, state restoration, fixed prompt caching and history precomputation. |
